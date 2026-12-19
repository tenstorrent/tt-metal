"""fp8idx.qdq_rows_tt (device) bit-exact vs fp8idx.qdq_rows (torch, reference fp8_qdq_groups), plus the e4m3 rounding
of fp8idx.e4m3_round_tt (ttnn's FP8_E4M3 dtype is ROW_MAJOR only) vs torch float8_e4m3fn (RNE, subnormal step 2^-9), plus time per call.
NEMOCHONK_MQA_FP8QDQ_FUSED=1: the same checks on the one-program qdq_rows_fused.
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


def boundary_rows_fp32(gen):
    """fp32 rows with amax just above 1.75 * 2^e (mantissa 1.75 + k 2^-23, k = 1..12): where the reference's fp32
    log2(amax / 448) rounds to the integer and its scale is half the exact ceil (decode agent's finding)."""
    rows = []
    for e in range(-24, 16):
        for k in range(1, 13):
            amax = (1.75 + k * 2.0**-23) * 2.0**e
            r = torch.randn(128, generator=gen).clamp(-1, 1) * 0.9 * amax
            r[k] = amax
            rows.append(r)
    x = torch.stack(rows).float()
    n = (x.shape[0] + 31) // 32 * 32
    return torch.cat([x, torch.zeros(n - x.shape[0], 128)])


def exact_scale(x):
    """2^ceil(log2(max(amax, 1e-10) / 448)) exactly (exponent mask; the device rule)."""
    a = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-10)
    p = (a.view(torch.int32) & 0x7F800000).view(torch.float32)
    return torch.where(a <= 1.75 * p, p * 2.0**-8, p * 2.0**-7)


def qdq_exact(x):
    s = exact_scale(x)
    return ((x.float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * s)


def main():
    mesh = CM.open_mesh()
    fails = []
    try:
        gen = torch.Generator().manual_seed(0)
        # (1) ttnn e4m3 rounding of y in [-448, 448]
        v, mids = e4m3_values()
        near = torch.cat([torch.nextafter(mids, torch.full_like(mids, 1e9)),
                          torch.nextafter(mids, torch.full_like(mids, -1e9))])  # 1 fp32 ulp off every tie
        y = torch.cat([v, mids, near, (torch.rand(60000, generator=gen) * 2 - 1) * 448,
                       (torch.rand(8000, generator=gen) * 2 - 1) * 2.0**-6])
        y = torch.cat([y, torch.zeros((-y.numel()) % 1024)]).reshape(1, 1, -1, 32)
        ref = y.to(torch.float8_e4m3fn).float()
        dev = down(F.e4m3_round_tt(up(mesh, y, ttnn.float32)))
        bad = dev != ref
        nb = int(bad.sum())
        ties = torch.isin(y, mids)
        sub = y.abs() < 2.0**-6
        print(f"RES e4m3_round_tt: {nb} / {y.numel()} differ (ties {int((bad & ties).sum())}, "
              f"subnormal range {int((bad & sub).sum())}, other {int((bad & ~ties & ~sub).sum())})", flush=True)
        for i in torch.nonzero(bad.flatten())[:12].flatten().tolist():
            print(f"  y {y.flatten()[i].item()!r} torch {ref.flatten()[i].item()!r} ttnn {dev.flatten()[i].item()!r}",
                  flush=True)
        if nb:
            fails.append(f"e4m3_round_tt {nb} differ")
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
        # (2a) fp32 rows (qI: the reference quantizes from fp32), wide dynamic range: full-mantissa values in the
        # subnormal range; bit-exact vs the exact-ceil qdq (REFLOG2 rows counted apart)
        xf = torch.randn(2048, 128, generator=gen) * torch.exp2(torch.randint(-14, 4, (2048, 128), generator=gen).float())
        d = down(F.qdq_rows_tt(up(mesh, xf.reshape(1, 4, -1, 128), ttnn.float32))).reshape(xf.shape)
        r_ex = qdq_exact(xf).bfloat16().float()
        lg = (torch.exp2(torch.ceil(torch.log2(xf.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448)))
              != exact_scale(xf)).flatten()
        bad = (d != r_ex).any(-1)
        nsub = int(((xf.abs() / exact_scale(xf)) < 2.0**-6).sum())
        print(f"RES qdq_rows_tt fp32 rows [1,4,512,128]: rows differing from the exact-ceil qdq {int(bad.sum())} / "
              f"{bad.numel()} ({nsub} values in the subnormal range); REFLOG2 rows {int(lg.sum())}", flush=True)
        if int(bad.sum()):
            fails.append(f"fp32 rows vs exact-ceil qdq: {int(bad.sum())}")
        # (2b) fp32 rows at the reference's log2 boundary: the device takes the exact ceil; rows where the reference
        # scale differs are counted apart (REFLOG2), never hidden; every row must equal the exact-ceil qdq
        xb = boundary_rows_fp32(gen)
        d = down(F.qdq_rows_tt(up(mesh, xb.reshape(1, 1, -1, 128), ttnn.float32))).reshape(xb.shape)
        r_ref = F.qdq_rows(xb).bfloat16().float()
        r_ex = qdq_exact(xb).bfloat16().float()
        s_ref = torch.exp2(torch.ceil(torch.log2(xb.abs().amax(-1, keepdim=True).clamp_min(1e-10) / 448)))
        lg = (s_ref != exact_scale(xb)).flatten()
        bad_ex = (d != r_ex).any(-1)
        same_ref = ~(d != r_ref).any(-1)
        print(f"REFLOG2 fp32 boundary rows: {int(lg.sum())} / {lg.numel()} have the reference scale = exact / 2 (fp32 "
              f"log2 rounds to the integer); device equals the exact-ceil qdq on {int((~bad_ex).sum())} / "
              f"{bad_ex.numel()} rows, the reference on {int(same_ref.sum())} (of the REFLOG2 rows: "
              f"{int((same_ref & lg).sum())})", flush=True)
        if int(bad_ex.sum()):
            fails.append(f"boundary rows vs exact-ceil qdq: {int(bad_ex.sum())}")
        # (3) time per call (warm): kI of an 8K chunk, qI of an 8K chunk
        for shape, dt in (([1, 1, 8192, 128], ttnn.bfloat16), ([1, 4, 8192, 128], ttnn.bfloat16),
                          ([1, 4, 8192, 128], ttnn.float32), ([1, 4, 1024, 128], ttnn.float32)):
            xt = up(mesh, torch.randn(shape) if dt == ttnn.float32 else torch.randn(shape).bfloat16(), dt)
            ttnn.deallocate(F.qdq_rows_tt(xt))
            ttnn.synchronize_device(mesh)
            t = time.perf_counter()
            for _ in range(5):
                ttnn.deallocate(F.qdq_rows_tt(xt))
            ttnn.synchronize_device(mesh)
            print(f"TIME qdq_rows_tt {shape} {dt} fused={int(F.fused_enabled())}: "
                  f"{(time.perf_counter() - t) / 5 * 1e3:.2f} ms", flush=True)
    finally:
        CM.close_mesh(mesh)
    print(f"FAILS (fused={int(F.fused_enabled())})", fails, flush=True)


if __name__ == "__main__":
    main()
