# SPDX-License-Identifier: Apache-2.0
"""Check dense FFN prefill on contiguous slices and partial final panels."""

import argparse
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..dense import HIDDEN, Dense
from ..gdp.check import verify
from ..gdp.check_connection import upload
from ..gdp.connection import Exchange
from ..gdp.mixer import allocate
from ..probe import traced_us
from .prompt_dense import bind_dense


def check(mesh, dense, exchange, ref, rows, start, blocked, resident, pipeline, *, alias_down=False):
    print("checking", rows, "prompt rows starting at", start, flush=True)
    count = len(ref["post_attention"])
    sl = torch.arange(start, start + rows)
    sl = (sl + 17 * (sl // count)) % count
    res = upload(mesh, ref["post_attention"][sl].reshape(-1, HIDDEN))
    out = allocate(mesh, 3 * rows, HIDDEN)
    if pipeline:
        control = allocate(mesh, 3 * rows, HIDDEN)
        original, old_x, old_update = bind_dense(dense, exchange, res, control, rows)
        original()
        reference = [ttnn.to_torch(ttnn.get_device_tensors(t)[0]).clone() for t in (old_x, old_update, control)]
    op, x, update = bind_dense(
        dense, exchange, res, out, rows, blocked=blocked, resident=resident, pipeline=pipeline, alias_down=alias_down
    )
    op()
    eager = []
    for name, t, limit in [("ffn_input", x, 0.01), ("ffn_output", update, 0.04), ("output", out, 0.02)]:
        assert verify(name, t, [ref[name][sl]] * 4, limit)
        ranks = [ttnn.to_torch(a) for a in ttnn.get_device_tensors(t)]
        assert len(ranks) == 4 and all(torch.equal(a, ranks[0]) for a in ranks[1:])
        eager.append(ranks[0].clone())
    if pipeline:
        for label, actual, expected in zip(("normalized", "update", "residual"), eager, reference, strict=True):
            diffs = int((actual != expected).sum().item())
            print(label, "differences against ordered control", diffs, flush=True)
            assert torch.equal(actual, expected)
    us = traced_us(mesh, op, group=2)
    for t, data in zip((x, update, out), eager):
        for a in ttnn.get_device_tensors(t):
            assert torch.equal(ttnn.to_torch(a), data)
    print(f"dense prefill {rows} rows {us:.3f} us, {us/rows:.3f} us/token, replay identical", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--rows", type=int, nargs="+", default=[128, 7, 33, 64, 127])
    p.add_argument("--layers", type=int, nargs="+", default=[1, 3, 69, 71])
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--readers", type=int, default=3)
    p.add_argument("--links", type=int, default=2)
    p.add_argument("--blocked", action="store_true")
    p.add_argument("--resident", action="store_true")
    p.add_argument("--pipeline", type=int, nargs="+", choices=range(1, 19))
    p.add_argument(
        "--pair-alias", action="store_true", help="Also test six-tile W2 output with the remote address alias"
    )
    args = p.parse_args()
    if args.pair_alias and not args.pipeline:
        p.error("--pair-alias requires a pipeline")
    if args.pipeline and (args.blocked or args.resident or any(r % 64 for r in args.rows)):
        p.error("Pipeline comparisons require whole 64-row panels and the ordered control")
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        exchange = Exchange(mesh, links=args.links)
        for index in args.layers:
            print("loading dense", index, flush=True)
            layer = Dense(mesh, ckpt, index, args.readers)
            ref = torch.load(args.goldens / f"layer_{index-1:02d}.pt", weights_only=True, mmap=True, map_location="cpu")
            for n in args.rows:
                for mode in args.pipeline or [0]:
                    for alias in (False, True) if args.pair_alias else (False,):
                        print("pipeline", mode, "alias" if alias else "original", flush=True)
                        check(
                            mesh,
                            layer,
                            exchange,
                            ref,
                            n,
                            args.start,
                            args.blocked,
                            args.resident,
                            mode,
                            alias_down=alias,
                        )
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
