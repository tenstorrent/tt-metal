"""sel32_t1 failed (kernel out all zero, scores wrong): stage-by-stage check. (A) scores32's ops one at a time vs torch
on one chip's rows; (B) the tau32 kernel writing into a pre-filled output (does it write, where), raw words.
Run (snapjob): python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill.test_sel32_dbg
"""
import torch

import ttnn
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt import common as CM
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa import fp8idx as F
from models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tt.mqa.sparse_prefill import sel32 as S


def rep(mesh, t, dtype):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))


def d0(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def cmp(name, dev, ref):
    dev = dev.reshape(ref.shape)
    err = (dev - ref).abs()
    print(f"{name}: shape {tuple(dev.shape)} max abs {err.max():.3e} exact {float((dev == ref).float().mean()):.4f} "
          f"ref absmax {ref.abs().max():.3e}; dev[0,:4] {dev.reshape(-1, dev.shape[-1])[0, :4].tolist()} ref[0,:4] "
          f"{ref.reshape(-1, ref.shape[-1])[0, :4].tolist()}", flush=True)


def main():
    mesh = CM.open_mesh()
    try:
        gen = torch.Generator().manual_seed(0)
        R, L = 64, 2080
        q = F.qdq_rows(torch.randn(4 * R, 128, generator=gen)).reshape(1, 4, R, 128)
        k = F.qdq_rows(torch.randn(L, 128, generator=gen)).reshape(1, 1, L, 128)
        w = torch.randn(1, 1, R, 32, generator=gen) * 0.05
        qd, kd, wd = rep(mesh, q, ttnn.bfloat16), rep(mesh, k, ttnn.bfloat16), rep(mesh, w, ttnn.float32)
        qh = ttnn.slice(qd, [0, 0, 0, 0], [1, 1, R, 128])
        cmp("slice qh", d0(qh), q[:, :1])
        m = ttnn.matmul(qh, kd, transpose_b=True, dtype=ttnn.float32, compute_kernel_config=S._cfg())
        mr = q[0, 0] @ k[0, 0].T
        cmp("matmul transpose_b", d0(m), mr)
        m2 = ttnn.matmul(qh, ttnn.transpose(kd, -2, -1), dtype=ttnn.float32, compute_kernel_config=S._cfg())
        cmp("matmul explicit transpose", d0(m2), mr)
        r = ttnn.relu(m)
        cmp("relu", d0(r), mr.relu())
        wh = ttnn.slice(wd, [0, 0, 0, 0], [1, 1, R, 1])
        cmp("slice wh", d0(wh), w[0, 0, :, :1])
        p = ttnn.multiply(r, wh)
        cmp("multiply col bcast", d0(p), mr.relu() * w[0, 0, :, :1])
        sc = S.scores32(qd, kd, wd, L - 64)
        ref = sum((q[0, h] @ k[0, 0].T).relu() * w[0, 0, :, h:h + 1] for h in range(4))
        pos = (L - 64) + torch.arange(R)
        ref = ref.masked_fill(torch.arange(L)[None] > pos[:, None], float("-inf"))
        cmp("scores32 (chip 0 rows)", d0(sc), ref)
        # (B) kernel output: pre-filled pattern, then tau32
        sc_b = ttnn.typecast(sc, ttnn.bfloat16)
        tau = rep(mesh, torch.full((1, 1, R, 1), 0.5), ttnn.bfloat16)
        pre = ttnn.from_torch(torch.full((1, 1, R, 32), 0x12345678, dtype=torch.int32), dtype=ttnn.uint32,
                              layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
        print(f"KERNEL pre-filled out {hex(int(ttnn.to_torch(ttnn.get_device_tensors(pre)[0]).reshape(R, 32)[0, 0]) & 0xFFFFFFFF)} "
              f"addr {pre.buffer_address()} sc addr {sc.buffer_address()} tau addr {tau.buffer_address()}", flush=True)
        out = S.tau32(sc, tau, out=pre)
        raw = ttnn.to_torch(ttnn.get_device_tensors(out)[0]).reshape(R, 32).to(torch.int64)
        print("KERNEL out rows 0..3 cols 0..7 (hex):", flush=True)
        for i in range(4):
            print("  ", " ".join(f"{int(x) & 0xFFFFFFFF:08x}" for x in raw[i, :9]), flush=True)
        print(f"KERNEL probe row 0 cols 16..20 (BRISC) {[hex(int(x) & 0xFFFFFFFF) for x in raw[0, 16:21]]} row 1 "
              f"(NCRISC) {[hex(int(x) & 0xFFFFFFFF) for x in raw[1, 16:21]]}", flush=True)
        print(f"KERNEL out nonzero words {int((raw != 0).sum())} of {raw.numel()}; tau tile chip0 {d0(tau)[0, 0, :2, 0].tolist()}",
              flush=True)
        del sc_b
    finally:
        CM.close_mesh(mesh)


if __name__ == "__main__":
    main()
