import sys, time
from models.autoports.tencent_hy4_1_flash.tools.probes.common import *

fab = sys.argv[1] if len(sys.argv) > 1 else None
t0 = time.time()
with mesh(fab) as m:
    print("open", round(time.time() - t0, 1), "s", m, "ids", m.get_device_ids())
    g = m.compute_with_storage_grid_size()
    print("grid", g, "dram grid", m.dram_grid_size(), "cluster", ttnn.cluster.get_cluster_type())
    print("L1 unreserved max", ttnn.device.get_max_worker_l1_unreserved_size(m))
    for bt in (ttnn.BufferType.DRAM, ttnn.BufferType.L1):
        v = ttnn.get_memory_view(m, bt)
        print(bt, {k: getattr(v, k) for k in dir(v) if not k.startswith("_") and k != "block_table"})
    for n in (0, 1):
        print("optimal bank->worker NOC", n, [(int(c.x), int(c.y)) for c in m.get_optimal_dram_bank_to_logical_worker_assignment([ttnn.NOC.NOC_0, ttnn.NOC.NOC_1][n])])
    cores = [(x, y) for y in range(g.y) for x in range(g.x)]
    s = l1(m, cores, 64)
    a = s.buffer_address()
    print("first l1 tensor addr", a, "size 256 -> top of L1", a + 256)
    k = kernel("where.cpp", cores, {c: [a] for c in cores})
    run(m, lambda r, c: ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[]), [s, s])
    for d, w in enumerate(read(s)):
        w = w.reshape(len(cores), -1)
        print("chip", d, "node", m.get_fabric_node_id(ttnn.MeshCoordinate(0, d)) if fab else "", "phys x of logical columns", [int(w[x, 0]) for x in range(g.x)],
              "phys y of rows", [int(w[y * g.x, 1]) for y in range(g.y)], "translated (0,0)", w[0, 4:8].tolist())
        ts = w[:, 8]; print("   dram translated noc0", [tuple(w[0, 16+4*b:18+4*b].tolist()) for b in range(8)], "noc1", [tuple(w[0, 18+4*b:20+4*b].tolist()) for b in range(8)])
    if fab:
        print("max payload", ttnn.get_tt_fabric_max_payload_size_bytes(), "hdr", ttnn.get_tt_fabric_packet_header_size_bytes(), "phys mesh", ttnn._ttnn.fabric.get_physical_mesh_shapes())
        n = [m.get_fabric_node_id(ttnn.MeshCoordinate(0, i)) for i in range(4)]
        for i in range(4):
            for j in range(4):
                if i != j:
                    try:
                        print(i, "->", j, "links", ttnn._ttnn.fabric.get_forwarding_link_indices(m, n[i], n[j]), "dir", ttnn._ttnn.fabric.get_eth_forwarding_direction(m, n[i], n[j]))
                    except Exception as e:
                        print(i, "->", j, str(e)[:200])
    # the largest single DRAM allocation
    lo, hi = 0, int(4278190080)
    hi //= 16384
    def ok(pages):
        try:
            t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, pages * 8, 4096]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, m, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(t); return True
        except Exception as e:
            return False
    while hi - lo > 64:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    print("largest DRAM tensor per chip:", lo * 8 * 16384, "bytes =", lo * 16384, "per bank")
