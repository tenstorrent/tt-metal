"""Shared expert (prefill) precision by stage, on device vs host, real g (whole-model dump): which step biases the
output (gain vs fp32). Stages: h = g W1^T (bfp8 W1, HiFi4), act = relu(16 tanh(h/16))^2 (ttnn chain, bf16), out = act
W2^T. Each device stage is compared with the host applied to the device's own input, so errors do not mix.

python -m models.autoports.mistralai_nemochonk_nano_95b_a7b_preview.tests.diag_shared [--T 1024]
"""
import argparse

import torch
import ttnn

from ..tt import ckpt
from ..tt.common import open_mesh, close_mesh, compute_cfg
from ..tt.moe import prefill as P
from .test_moe_prefill import relu2c


def st(t, g):
    t, g = t.double().flatten(), g.double().flatten()
    return f"rel {((t - g).norm() / g.norm()).item():.3e} gain {float((t * g).sum() / (g * g).sum()):.5f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--block", type=int, default=3)
    a = ap.parse_args()
    blk = ckpt.blocks()[a.block]
    pre = ckpt.sub(blk, "ffn")
    s1 = ckpt.linear(pre + "shared_experts.w1").float()  # [1024, 3072]
    s2 = ckpt.linear(pre + "shared_experts.w2").float()  # [3072, 1024]
    d = torch.load(f"/home/ttuser/bringup-nemochonk-claude/cache/moe_ug/ug_b{a.block}_T8192.pt")
    T = a.T
    g = d["g"][:T].float()
    mesh = open_mesh()
    try:
        w = P.prepare_moe_weights(mesh, blk)
        dev = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(T, -1)  # noqa: E731
        devsum = lambda t: sum(ttnn.to_torch(x).float().reshape(T, -1) for x in ttnn.get_device_tensors(t))  # noqa
        s1q = ttnn.to_torch(ttnn.get_device_tensors(w.s1_t)[0]).float().reshape(3072, -1)  # chip 0 [3072, 256]
        s2q = ttnn.to_torch(ttnn.get_device_tensors(w.s2_t)[0]).float().reshape(-1, 3072)  # chip 0 [256, 3072]
        H = s1q.shape[1]
        rep = ttnn.ReplicateTensorToMesh(mesh)
        g_t = ttnn.from_torch(g.reshape(1, 1, T, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh,
                              mesh_mapper=rep, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gb = g.bfloat16().float()
        print(f"RES weights chip0 vs bf16 ckpt: s1 {st(s1q, s1.T[:, :H])}  s2 {st(s2q, s2.T[:H])}", flush=True)
        for fid in ("hifi4", "hifi2"):
            cfg = compute_cfg(fid, packer_l1_acc=True)
            h = ttnn.linear(g_t, w.s1_t, dtype=ttnn.float32, compute_kernel_config=cfg)
            print(f"RES {fid} h (fp32 out) vs host g@s1q: {st(dev(h), gb @ s1q)}", flush=True)
            ttnn.deallocate(h)
        cfg = compute_cfg("hifi4", packer_l1_acc=True)
        h = ttnn.linear(g_t, w.s1_t, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        hd = dev(h)
        print(f"RES h (bf16 out) vs host: {st(hd, gb @ s1q)}", flush=True)
        # activation variants on the device's own h
        t = ttnn.tanh(ttnn.multiply(h, 1.0 / 16.0), fast_and_approximate_mode=False)
        t = ttnn.relu(ttnn.multiply(t, 16.0))
        act = ttnn.multiply(t, t)
        print(f"RES act ttnn chain (bf16) vs exact on device h: {st(dev(act), relu2c(hd))}", flush=True)
        th = ttnn.tanh(ttnn.multiply(h, 1.0 / 16.0), fast_and_approximate_mode=False)
        print(f"RES tanh(h/16) (bf16) vs exact: {st(dev(th), torch.tanh(hd / 16))}", flush=True)
        hf = ttnn.typecast(h, ttnn.float32)
        thf = ttnn.tanh(ttnn.multiply(hf, 1.0 / 16.0), fast_and_approximate_mode=False)
        print(f"RES tanh(h/16) (fp32 tensors) vs exact: {st(dev(thf), torch.tanh(hd / 16))}", flush=True)
        tf = ttnn.relu(ttnn.multiply(thf, 16.0))
        actf = ttnn.multiply(tf, tf)
        print(f"RES act ttnn chain (fp32) vs exact: {st(dev(actf), relu2c(hd))}", flush=True)
        ad = dev(act)
        out = ttnn.linear(act, w.s2_t, dtype=ttnn.bfloat16, compute_kernel_config=cfg)
        print(f"RES out chip0 vs host act_dev@s2q: {st(dev(out), ad @ s2q)}", flush=True)
        sh = P.shared_expert(w, g_t)
        ref = relu2c(g @ s1.T) @ s2.T
        print(f"RES shared_expert (sum of chips) vs fp32: {st(devsum(sh), ref)}", flush=True)
    finally:
        close_mesh(mesh)


if __name__ == "__main__":
    main()
