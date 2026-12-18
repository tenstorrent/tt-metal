"""GDP prefill: times the step-expansion / o-select layout variants (per chip shapes) and checks each gives the same
tensor as the current path. k [1,T,2304] -> [1,3T,768]; v [1,T,1152] -> [1,3T,384]; q [1,T,768] -> qx [1,3T,768]
with q_t at row 3t+2 (rows 3t, 3t+1 are don't-care: their outputs are discarded); o [1,3T,6,64] fp32 ROW_MAJOR ->
rows 3t+2 as [1,1,T,384] TILE. Also probes whether chunk_gated_delta_rule takes ROW_MAJOR inputs."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
import ttnn  # noqa: E402


def timeit(mesh, fn, n):
    out = fn()
    ttnn.synchronize_device(mesh)
    t0 = time.time()
    for _ in range(n):
        o = fn()
        for t in (o if isinstance(o, (list, tuple)) else [o]):
            ttnn.deallocate(t)
    ttnn.synchronize_device(mesh)
    return out, 1e3 * (time.time() - t0) / n


def host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def main():
    shape = tuple(int(v) for v in os.environ.get("NEMOCHONK_MESH", "1x4").split("x"))
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*shape))
    rep = ttnn.ReplicateTensorToMesh(mesh)
    dram = ttnn.DRAM_MEMORY_CONFIG
    try:
        for T in (2048, 8192):
            n = 6
            mk = lambda w, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
                torch.randn(1, T, w), dtype=dt, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep)
            q, k, v = mk(768), mk(2304), mk(1152)
            # --- k / v expansion
            ref, t = timeit(mesh, lambda: ttnn.reshape(k, (1, 3 * T, 768)), n)
            print(f"[exp] T={T} k reshape TILE (current)          {t:6.3f} ms", flush=True)
            out, t = timeit(mesh, lambda: ttnn.to_layout(ttnn.reshape(ttnn.to_layout(k, ttnn.ROW_MAJOR_LAYOUT),
                                                                       (1, 3 * T, 768)), ttnn.TILE_LAYOUT), n)
            print(f"[exp] T={T} k RM round trip                   {t:6.3f} ms  same={torch.equal(host(out), host(ref))}",
                  flush=True)
            _, t = timeit(mesh, lambda: ttnn.reshape(v, (1, 3 * T, 384)), n)
            print(f"[exp] T={T} v reshape TILE (current)          {t:6.3f} ms", flush=True)
            # --- q expansion
            def q_cur():
                zq = ttnn.zeros((1, T, 1536), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh)
                return ttnn.reshape(ttnn.concat([zq, q], dim=-1), (1, 3 * T, 768))
            ref, t = timeit(mesh, q_cur, n)
            print(f"[exp] T={T} q zeros+concat+reshape (current) {t:6.3f} ms", flush=True)
            sel = host(ref)[0, 2::3]
            for name, fn in (
                ("q concat x3 + reshape", lambda: ttnn.reshape(ttnn.concat([q, q, q], dim=-1), (1, 3 * T, 768))),
                ("q repeat_interleave", lambda: ttnn.repeat_interleave(q, 3, dim=1)),
                ("q RM concat x3 reshape", lambda: ttnn.to_layout(ttnn.reshape(ttnn.concat(
                    [ttnn.to_layout(q, ttnn.ROW_MAJOR_LAYOUT)] * 3, dim=-1), (1, 3 * T, 768)), ttnn.TILE_LAYOUT)),
            ):
                try:
                    out, t = timeit(mesh, fn, n)
                    ok = torch.equal(host(out)[0, 2::3], sel)
                    print(f"[exp] T={T} {name:31s} {t:6.3f} ms  rows 3t+2 ok={ok}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[exp] T={T} {name}: FAILED {str(e).splitlines()[0][:160]}", flush=True)
            # --- o select
            o = ttnn.from_torch(torch.randn(1, 3 * T, 6, 64), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                device=mesh, mesh_mapper=rep, memory_config=dram)

            def o_cur():
                x = ttnn.reshape(o, (1, T, 3 * 384))
                x = ttnn.slice(x, (0, 0, 768), (1, T, 1152))
                return ttnn.to_layout(ttnn.reshape(x, (1, 1, T, 384)), ttnn.TILE_LAYOUT)
            ref, t = timeit(mesh, o_cur, n)
            print(f"[exp] T={T} o reshape+slice+tile (current)    {t:6.3f} ms", flush=True)
            for name, fn in (
                ("o strided slice + tile", lambda: ttnn.to_layout(ttnn.reshape(ttnn.slice(
                    o, (0, 2, 0, 0), (1, 3 * T, 6, 64), (1, 3, 1, 1)), (1, 1, T, 384)), ttnn.TILE_LAYOUT)),
                ("o tile then slice", lambda: ttnn.slice(ttnn.to_layout(ttnn.reshape(o, (1, 1, T, 1152)),
                                                                        ttnn.TILE_LAYOUT), (0, 0, 0, 768),
                                                         (1, 1, T, 1152))),
            ):
                try:
                    out, t = timeit(mesh, fn, n)
                    print(f"[exp] T={T} {name:31s} {t:6.3f} ms  same={torch.equal(host(out), host(ref))}",
                          flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[exp] T={T} {name}: FAILED {str(e).splitlines()[0][:160]}", flush=True)
            for t_ in (q, k, v, o):
                ttnn.deallocate(t_)
        # --- does the recurrence take ROW_MAJOR q/k/v?
        T = 256
        qx = ttnn.from_torch(torch.randn(1, 3 * T, 768) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=mesh, mesh_mapper=rep)
        vx = ttnn.from_torch(torch.randn(1, 3 * T, 384) * 0.1, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=mesh, mesh_mapper=rep)
        g = ttnn.from_torch(-torch.rand(1, 3 * T, 6) * 0.1, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=rep)
        b = ttnn.from_torch(torch.rand(1, 3 * T, 6), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh,
                            mesh_mapper=rep)
        try:
            ttnn.transformer.chunk_gated_delta_rule(qx, qx, vx, g, b, scale=128 ** -0.5, output_final_state=True,
                                                    chunk_size=32, num_key_heads=6, exact_state=True)
            ttnn.synchronize_device(mesh)
            print("[exp] recurrence accepts ROW_MAJOR q/k/v", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[exp] recurrence ROW_MAJOR: FAILED {str(e).splitlines()[0][:200]}", flush=True)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
