import time, ttnn, torch
from ttnn.operations.g6_zeros import g6_zeros
from ttnn.operations.g6_zeros import g6_zeros_program_descriptor as pdm

dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
dev.enable_program_cache()
T = ttnn.TILE_LAYOUT
L = ttnn.L1_MEMORY_CONFIG
forms = [((1, 1, 512, 128), ttnn.bfloat16), ((1, 1, 2048, 1024), ttnn.bfloat16), ((2, 64, 64), ttnn.bfloat8_b)]
N = 200
for shape, dt in forms:
    kw = dict(dtype=dt, layout=T, device=dev, memory_config=L)
    for _ in range(2):
        t0 = time.perf_counter()
        for _ in range(N):
            o = ttnn.zeros(list(shape), **kw)
            ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        st = (time.perf_counter() - t0) / N * 1e6
    line = ["stock %.1f" % st]
    for bpc in (1, 2, 4, 8, 14, 28, 55, 110):

        def run():
            out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, T, dev, L)
            plan = pdm.make_plan(
                out.buffer_num_pages(),
                out.buffer_aligned_page_size(),
                dev,
                buffer_type=ttnn.BufferType.L1,
                banks_per_core=bpc,
            )
            return out, plan

        out, plan = run()
        desc = pdm.create_program_descriptor(out, plan)
        o = ttnn.generic_op([out], desc)
        ttnn.synchronize_device(dev)
        ok = bool((ttnn.to_torch(o).float() == 0).all())
        ttnn.deallocate(o)
        for _ in range(2):
            t0 = time.perf_counter()
            for _ in range(N):
                out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dt, T, dev, L)
                w = desc.kernels[0]
                w.common_runtime_args = [out.buffer_address()]
                desc.kernels = [w]
                o = ttnn.generic_op([out], desc)
                ttnn.deallocate(o)
            ttnn.synchronize_device(dev)
            us = (time.perf_counter() - t0) / N * 1e6
        line.append("bpc%d(%dc)%s %.1f" % (bpc, plan.num_cores, "" if ok else "BAD", us))
    print("P", shape, dt, " | ".join(line))
ttnn.close_mesh_device(dev)
