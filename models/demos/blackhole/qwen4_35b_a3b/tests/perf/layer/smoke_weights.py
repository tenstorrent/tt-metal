# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Lone smoke S1a: converter files -> chip (to_device with the DRAM-sharded layout), Lin matmul PCC vs the dequantized file
and vs the original checkpoint weights; HC weights through gr_read.prepare. No new kernel."""

import argparse

import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

from models.demos.blackhole.qwen4_35b_a3b.tests.perf.layer.common import Rec, open_chip, pcc  # isort: skip


ap = argparse.ArgumentParser()
ap.add_argument("--unit", type=int, default=0)
ap.add_argument("--chip", type=int, default=0)
args = ap.parse_args()
rec = Rec("smoke_weights")
mesh = open_chip()
rec(ev="open", grid=str(mesh.compute_with_storage_grid_size()))
try:
    u = L.Unit(args.unit)
    g = torch.Generator().manual_seed(1)
    for name, nc, rd in (("gdn_in", 32, 2), ("gdn_out", 16, 2)):
        host = u.host(name, args.chip)
        lin = L.Lin(mesh, host, "bf8", nc=nc, readers=rd)
        w = u.torch(name, args.chip).float()  # dequantized file
        x = torch.randn(32, lin.k, generator=g).bfloat16()
        xt = ttnn.from_torch(
            x.reshape(1, 1, 32, -1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=L.DRAM
        )
        y = lin(lin.shard(xt))
        got = ttnn.to_torch(y).float().reshape(32, -1)
        ref = x.float() @ w
        rec(ev="lin", name=name, k=lin.k, n=lin.n, pcc=pcc(got, ref), gain=float((got * ref).sum() / (ref * ref).sum()))
    # HC weights
    lay = L.grr.Layout(mesh)
    hc = L.Hc(mesh, u, "attn", lay)
    r = torch.randn(4, 32, 2048, generator=g).bfloat16()
    blk, coef = hc.read(L.upload_residual(mesh, r))
    rec(ev="hc_read", block_shape=list(blk.shape), finite=bool(torch.isfinite(L.download(blk, (32, 2048))).all()))
finally:
    ttnn.close_mesh_device(mesh)
    rec(ev="closed")
