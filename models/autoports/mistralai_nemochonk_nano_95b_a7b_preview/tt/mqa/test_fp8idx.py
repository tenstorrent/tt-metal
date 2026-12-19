"""fp8idx.qdq_rows_tt (device) bit-exact vs fp8idx.qdq_rows (torch, reference fp8_qdq_groups), plus the e4m3 rounding
of ttnn.typecast fp32 -> fp8_e4m3 -> fp32 vs torch float8_e4m3fn (RNE, subnormal step 2^-9), plus time per call.
Run (LANE=card snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.test_fp8idx
"""
import time

import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import fp8idx as F


def up(mesh, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def down(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def e4m3_values():
    """Every finite e4m3fn value (both signs), and the midpoints between neighbours."""
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    v = torch.unique(v[torch.isfinite(v)])
    mids = (v[1:] + v[:-1]) / 2
    return v, mids


def crafted_rows(gen):
    rows = []
    for _ in range(600):  # gaussian rows at random scales
        rows.append(torch.randn(128, generator=gen) * 2.0 ** torch.randint(-12, 12, (1,), generator=gen).item())
    for e in range(-20, 12):  # amax exactly 1.75 * 2^e, just above, exactly 2^e, just below 2^e
        for m in (1.75, 1.7578125, 1.0, 1.9921875, 1.25):
            r = torch.randn(128, generator=gen).clamp(-1, 1) * 0.9 * m * 2.0**e
            r[int(torch.randint(128, (1,), generator=gen))] = -m * 2.0**e if e % 2 else m * 2.0**e
            rows.append(r)
    v, mids = e4m3_values()
    s = 2.0**-3  # amax 448 * s -> scale s exactly: e4m3 ties and subnormals in units of s
    for k in range(0, mids.numel(), 127):
        r = torch.zeros(128)
        r[0] = 448 * s
        seg = mids[k:k + 127] * s
        r[1:1 + seg.numel()] = seg
        rows.append(r)
    rows.append(torch.zeros(128))  # all-zero group -> 0
    r = torch.zeros(128)
    r[5] = 3e-38  # tiny amax (below the 1e-10 floor)
    rows.append(r)
    x = torch.stack(rows)
    n = (x.shape[0] + 31) // 32 * 32
    return torch.cat([x, torch.zeros(n - x.shape[0], 128)]).bfloat16()


def main():
    mesh = CM.open_mesh()
    fails = []
    try:
        gen = torch.Generator().manual_seed(0)
        # (1) ttnn e4m3 rounding of y in [-448, 448]
        v, mids = e4m3_values()
        y = torch.cat([v, mids, (torch.rand(60000, generator=gen) * 2 - 1) * 448,
                       (torch.rand(8000, generator=gen) * 2 - 1) * 2.0**-6])
        y = torch.cat([y, torch.zeros((-y.numel()) % 1024)]).reshape(1, 1, -1, 32)
        ref = y.to(torch.float8_e4m3fn).float()
        dev = down(ttnn.typecast(ttnn.typecast(up(mesh, y, ttnn.float32), ttnn.fp8_e4m3), ttnn.float32))
        bad = dev != ref
        nb = int(bad.sum())
        ties = torch.isin(y, mids)
        sub = y.abs() < 2.0**-6
        print(f"RES typecast fp32->fp8_e4m3->fp32: {nb} / {y.numel()} differ (ties {int((bad & ties).sum())}, "
              f"subnormal range {int((bad & sub).sum())}, other {int((bad & ~ties & ~sub).sum())})", flush=True)
        for i in torch.nonzero(bad.flatten())[:12].flatten().tolist():
            print(f"  y {y.flatten()[i].item()!r} torch {ref.flatten()[i].item()!r} ttnn {dev.flatten()[i].item()!r}",
                  flush=True)
        if nb:
            fails.append(f"typecast e4m3 {nb} differ")
        # (2) qdq_rows_tt vs the torch reference, bit-exact, kI shape [1,1,N,128] and qI shape [1,4,N,128]
        x = crafted_rows(gen)
        for shape in ([1, 1, x.shape[0], 128], [1, 4, x.shape[0] // 4 // 32 * 32, 128]):
            n = shape[0] * shape[1] * shape[2]
            xs = x[:n].reshape(shape)
            for in_dt in (ttnn.bfloat16, ttnn.float32):
                xt = up(mesh, xs.float() if in_dt == ttnn.float32 else xs, in_dt)
                d = down(F.qdq_rows_tt(xt))
                r = F.qdq_rows(xs.float()).bfloat16().float()
                rb = (d != r).any(-1)
                amax = xs.float().abs().amax(-1, keepdim=True)
                s_ref = torch.exp2(torch.ceil(torch.log2(amax.clamp_min(1e-10) / 448)))
                s_dev = down(F.scales_tt(ttnn.max(ttnn.abs(up(mesh, xs.float(), ttnn.float32)), dim=-1,
                                                  keepdim=True))[0])[..., :1]
                sb = int((s_dev != s_ref).sum())
                print(f"RES qdq_rows_tt {shape} in {in_dt}: rows differing {int(rb.sum())} / {rb.numel()}, max |diff| "
                      f"{float((d - r).abs().max()):.3e}, scales differing {sb}", flush=True)
                for idx in torch.nonzero(rb)[:4].tolist():
                    row = tuple(idx)
                    j = int(torch.nonzero(d[row] != r[row])[0])
                    print(f"  row {row} amax {amax[row].item()!r} s ref {s_ref[row].item()!r} dev "
                          f"{s_dev[row].item()!r}; col {j}: x {xs[row][j].item()!r} ref {r[row][j].item()!r} dev "
                          f"{d[row][j].item()!r}", flush=True)
                if int(rb.sum()) or sb:
                    fails.append(f"qdq {shape} {in_dt}: {int(rb.sum())} rows, {sb} scales")
        # (3) time per call (warm): kI of an 8K chunk, qI of an 8K chunk
        for shape in ([1, 1, 8192, 128], [1, 4, 8192, 128]):
            xt = up(mesh, torch.randn(shape).bfloat16(), ttnn.bfloat16)
            ttnn.deallocate(F.qdq_rows_tt(xt))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            for _ in range(5):
                ttnn.deallocate(F.qdq_rows_tt(xt))
            ttnn.synchronize_device(mesh)
            print(f"TIME qdq_rows_tt {shape}: {(time.perf_counter() - t) / 5 * 1e3:.2f} ms", flush=True)
    finally:
        CM.close_mesh(mesh)
    print("FAILS", fails, flush=True)


if __name__ == "__main__":
    main()
