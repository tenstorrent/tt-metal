#!/usr/bin/env python3
"""Which op of the GDN gate chain differs between ttnn and the gdnpro program: the ttnn broadcast add / multiply vs
exact fp32 (host), ttnn.softplus vs host softplus, on random data shaped like the gate inputs (no weights needed).
Run through tools/devjob.sh: python -u tests/debug_gate_ops.py"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from tt.fused.common import open_q4_mesh  # noqa: E402

import ttnn  # noqa: E402


def main():
    md = open_q4_mesh()
    rep = ttnn.ReplicateTensorToMesh(md)
    up = lambda t: ttnn.from_torch(  # noqa: E731
        t,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=md,
        mesh_mapper=rep,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    host = lambda t: ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()  # noqa: E731
    try:
        torch.manual_seed(0)
        a = torch.randn(1, 1, 128, 16) * 4
        b = torch.randn(1, 1, 1, 16)
        A, B = up(a), up(b)
        s = host(ttnn.add(A, B))
        print(f"[ops] add bcast-row: max |ttnn - fp32| {(s - (a + b)).abs().max().item():.3e}", flush=True)
        s_full = host(ttnn.add(A, up(b.expand(1, 1, 128, 16).contiguous())))
        print(f"[ops] add full     : max |ttnn - fp32| {(s_full - (a + b)).abs().max().item():.3e}", flush=True)
        m = host(ttnn.multiply(A, B))
        print(f"[ops] mul bcast-row: max |ttnn - fp32| {(m - (a * b)).abs().max().item():.3e}", flush=True)
        sp = host(ttnn.softplus(A, beta=1.0, threshold=20.0))
        ref = torch.nn.functional.softplus(a.double(), beta=1.0, threshold=20.0).float()
        print(
            f"[ops] softplus     : max |ttnn - fp64| {(sp - ref).abs().max().item():.3e} "
            f"(rel {((sp - ref).abs() / ref.abs().clamp(min=1e-6)).max().item():.3e})",
            flush=True,
        )
        sg = host(ttnn.sigmoid(A))
        print(
            f"[ops] sigmoid      : max |ttnn - fp64| {(sg - torch.sigmoid(a.double()).float()).abs().max().item():.3e}"
        )
    finally:
        ttnn.close_mesh_device(md)


if __name__ == "__main__":
    main()
