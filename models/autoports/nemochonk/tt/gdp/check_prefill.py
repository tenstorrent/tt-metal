# SPDX-License-Identifier: Apache-2.0
"""Check an eight-token chunked prefill step and both persistent states."""

import argparse
import os
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..probe import traced_us
from .cases import fixtures, parameters, state_tiles
from .check import verify
from .op import BF16, FP32, dram
from .prefill_cases import prepare
from .prefill_op import constants, stage


def check(mesh, w, gold, start, rows, groups, timing, dump):
    print("start", start, "rows", rows, "groups", groups, flush=True)
    x = gold["attention_input"]
    if start + rows > len(x):
        print("Microbenchmark using cycled input rows beyond the short corpus.")
        x = x.repeat(((start + rows + len(x) - 1) // len(x), 1))
    p, h, s, y, nh, ns = fixtures(w, x, range(start, start + rows), endpoints=True)
    packed = dram(mesh, parameters(w).chunk(4), BF16)
    history = dram(mesh, [a.reshape(6, 2112) for a in h.chunk(4)], BF16)
    state = dram(mesh, [state_tiles(a) for a in s.chunk(4)], FP32)
    projected = dram(mesh, [a.reshape(-1, 784) for a in p.chunk(4, 1)], BF16)
    output = dram(mesh, [torch.zeros(rows * 6, 64)] * 4, BF16)
    mask = constants(mesh)
    debug = dram(mesh, [torch.zeros(120, 1024)] * 4, FP32) if dump else None
    kernels, cbs, sems = stage(
        mesh, packed, history, state, projected, output, mask, rows, groups, diagnostic=debug, start=start
    )
    program = ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems)

    tensors = [packed, history, state, projected, mask] + ([debug] if dump else []) + [output]

    def run():
        ttnn.generic_op(tensors, program)

    run()
    if dump:
        captured = torch.cat(
            [
                ttnn.to_torch(t).float().reshape(120, 2, 2, 16, 16).transpose(2, 3).reshape(1, 120, 32, 32)
                for t in ttnn.get_device_tensors(debug)
            ]
        )
        result = captured[:, 78:].reshape(24, 7, 32, 32)
        captured = captured[:, :78].reshape(24, 13, 32, 32)
        b, m, k, d = prepare(w, p[:8], h)
        gates = torch.zeros(24, 32, 64)
        gates[:, 3 : len(p[:8]) * 4 : 4] = torch.nn.functional.silu(p[:8, :, 708:772]).transpose(0, 1)
        u = b + m @ s
        z = -u * gates / 128**0.5
        r = torch.rsqrt(z.square().mean(-1) + 1.0e-5)
        gamma = w("o_norm.weight").reshape(24, 1, 64).expand(24, 8, 64)
        for name, dev, ref in [
            ("u", torch.cat(result[:, :2].unbind(1), -1)[:, 3::4], u[:, 3::4]),
            ("z", torch.cat(result[:, 2:4].unbind(1), -1)[:, 3::4], z[:, 3::4]),
            ("r", result[:, 4, 3::4, 0], r[:, 3::4]),
            ("gamma", torch.cat(result[:, 5:7].unbind(1), -1)[:, 3::4], gamma),
            ("W", torch.cat(captured[:, :4].unbind(1), -1), m),
            ("K", captured[:, 4:8].reshape_as(k), k),
            ("P", torch.cat(captured[:, 8:10].unbind(1), -1), b),
            ("gate", torch.cat(captured[:, 10:12].unbind(1), -1), gates),
            ("d", captured[:, 12, :1, :1], d),
        ]:
            print(name, "rel", float((dev - ref).norm() / ref.norm()), "max", float((dev - ref).abs().max()))
            print(name, dev.flatten()[:4].tolist(), ref.flatten()[:4].tolist())
            if name in ("P", "W"):
                print(
                    name,
                    "queries rel",
                    float((dev[:, 3::4] - ref[:, 3::4]).norm() / ref[:, 3::4].norm()),
                    "row 3",
                    dev[0, 3, :4],
                    ref[0, 3, :4],
                )
    good = verify("history", history, nh.bfloat16().float().chunk(4), 0)
    good &= verify("state", state, [state_tiles(a) for a in ns.chunk(4)], 0.03)
    good &= verify("gated", output, y.chunk(4, 1), 0.04)
    if not good:
        actual = torch.cat([ttnn.to_torch(t).float().view(rows, 6, 64) for t in ttnn.get_device_tensors(output)], 1)
        print("relative per row", ((actual - y).flatten(1).norm(dim=-1) / y.flatten(1).norm(dim=-1)).tolist()[:32])
    if good and timing:
        us = traced_us(mesh, run, group=2)
        print(f"prefill GDP {rows} rows {us:.3f} us, {us/rows:.3f} us/token")
    return good


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 70])
    p.add_argument("--rows", type=int, nargs="+", default=[128])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--groups", type=int, nargs="+", default=[8])
    p.add_argument("--timing", action="store_true")
    p.add_argument(
        "--goldens",
        type=Path,
        default=Path(os.environ["TT_METAL_HOME"]) / "models/autoports/nemochonk/reference/_local/short",
    )
    p.add_argument("--dump", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    good = True
    try:
        for i in args.layers:
            print("GDP mixer", i)
            gold = torch.load(args.goldens / f"layer_{i:02d}.pt", weights_only=True, mmap=True)

            def w(k):
                return ckpt(f"layers.{i}.attention." + k)

            for rows in args.rows:
                for groups in args.groups:
                    good &= check(mesh, w, gold, args.start, rows, groups, args.timing, args.dump)
                    if not good:
                        break
                if not good:
                    break
            if not good:
                break
    finally:
        ttnn.close_mesh_device(mesh)
    assert good


if __name__ == "__main__":
    main()
