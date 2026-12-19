"""Prefill all-reduce probe: ttnn.all_reduce of [S, 3840] bf16 over the 1x2 mesh, per num_links (None = default
discovery) and topology; traced, µs per call. env: AR_S (4096,256), AR_LINKS (0,1,2,3,4; 0 = default),
AR_MODE (ar: all_reduce; ag: all_gather on a new dim + fast_reduce_nc; agsum: all_gather + ttnn.sum)."""
import os
import time

import torch

import ttnn


def main():
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 2), trace_region_size=64 << 20)
    try:
        for S in [int(v) for v in os.environ.get("AR_S", "4096,256").split(",")]:
            x = ttnn.from_torch(
                torch.randn(1, 1, S, 3840),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            for nl in [int(v) for v in os.environ.get("AR_LINKS", "0,1,2,3,4").split(",")]:
                kw = {"num_links": nl} if nl else {}
                try:
                    mode = os.environ.get("AR_MODE", "ar")

                    def allred(x):
                        if mode == "ar":
                            return ttnn.all_reduce(x, cluster_axis=1, topology=ttnn.Topology.Linear, **kw)
                        g = ttnn.all_gather(x, dim=1, cluster_axis=1, topology=ttnn.Topology.Linear, **kw)
                        if mode == "ag":
                            r = ttnn.experimental.fast_reduce_nc(g, dims=[1], output=None, compute_kernel_config=None)
                        else:
                            r = ttnn.sum(g, dim=1, keepdim=True)
                        ttnn.deallocate(g)
                        return r

                    y = allred(x)
                    ref = ttnn.to_torch(ttnn.get_device_tensors(y)[0]).reshape(1, 1, S, 3840)
                    ok = torch.allclose(ref, 2 * ttnn.to_torch(ttnn.get_device_tensors(x)[0]), rtol=0.02, atol=0.05)
                    ttnn.deallocate(y)
                    tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                    for _ in range(10):
                        y = allred(x)
                        ttnn.deallocate(y)
                    ttnn.end_trace_capture(mesh, tid, cq_id=0)
                    ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                    t = time.perf_counter()
                    for _ in range(5):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(mesh)
                    dt = (time.perf_counter() - t) / 50
                    ttnn.release_trace(mesh, tid)
                    mb = S * 3840 * 2 / 1e6
                    print(
                        f"{mode} S={S} links={nl or 'default'}: {dt*1e6:.1f} us/all_reduce ({mb/dt/1e3:.1f} GB/s of {mb:.1f} MB) ok={ok}",
                        flush=True,
                    )
                except Exception as e:
                    print(f"S={S} links={nl or 'default'}: failed {str(e).splitlines()[0][:160]}", flush=True)
            ttnn.deallocate(x)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
