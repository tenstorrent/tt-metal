# SPDX-License-Identifier: Apache-2.0
"""Standalone batched MoE timing masks. The outputs are intentionally invalid."""

import argparse
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..batch.wide import Boundary
from ..dense import Wide
from ..dispatch import DEFAULT_RING_KIB, worker_l1_size
from ..probe import traced_us
from . import LATENT, SHARED, MoE, multi
from .check_multi import unpack


class ProbeGroup(multi.Group):
    mask = 0

    def fragment(self, *args):
        buffers, kernels = super().fragment(*args)
        if self.role != SHARED:
            dma, _, math = kernels
            if self.mask & (2 if self.role == LATENT else 1):
                dma.defines = [*dma.defines, ("NEMO_HOT_STRIPE_PROBE", "1")]
            if self.mask & (8 if self.role == LATENT else 4):
                math.defines = [*math.defines, ("NEMO_ONE_K_PROBE", "1")]
            if self.role != LATENT and self.mask & 16:
                math.defines = [*math.defines, ("NEMO_SKIP_SFPU_PROBE", "1")]
        return buffers, kernels


def run(mesh, ckpt, b, args, layer):
    model = MoE(mesh, ckpt, layer, args.cache)
    gold = torch.load(args.folder / f"layer_{layer:02d}.pt", weights_only=True, mmap=True)
    pos = torch.tensor([0, 17, 235, 511, *range(119, 131)])
    if args.stride is not None:
        if not 1 <= args.stride or args.stride * 15 >= len(gold["input"]):
            raise ValueError("Stride needs sixteen valid source rows")
        pos = torch.arange(16) * args.stride
    old = b.alloc(9, gold["input"][pos], dtype=ttnn.float32)
    res = b.alloc(9, gold["post_attention"][pos], dtype=ttnn.float32)
    for batch in args.batches:
        expected = None
        for mask in args.masks:
            ProbeGroup.mask = mask

            def bind(site):
                return multi.bind_moe(
                    model,
                    b,
                    site,
                    old,
                    res,
                    b.residuals[1],
                    batch,
                    depth=4,
                    pipeline=True,
                    reuse=args.reuse,
                    striped=True,
                    profile="workers" if args.workers else True,
                )

            step, view = bind(0)
            other, _ = bind(1)
            us = traced_us(mesh, lambda: (step(), other()), group=4) / 2
            pages = 10 if args.workers else 1
            selected = unpack(view["selected"], pages * batch).reshape(batch, -1).view(torch.int32)
            ids = selected[:, :10]
            if expected is None:
                expected = ids.clone()
            assert torch.equal(ids, expected)
            if args.workers:
                grid = selected[0, 32 : 32 + 9 * 32 * 16].reshape(9, 32, 16)
                events = grid[:, 0]
                cycles = (grid - events[8, 0]) / 1350
                # Both sides of each worker use the same bank-major index.
                for i, name in enumerate(("shared", "gate", "latent", "expert")):
                    width = (4, 2, 3, 2)[i]
                    stride = 3 if i == 2 else 4
                    cols = torch.tensor([b * stride + r for b in range(8) for r in range(width)])
                    for j, side in [(i, "reader"), (i + 4, "traffic")]:
                        samples = cycles[j, cols]
                        assert (samples[:, 15] > samples[:, 0]).all()
                        print(
                            "worker",
                            name,
                            side,
                            "last per bank us",
                            [round(float(v), 2) for v in samples[:, 15].reshape(8, width).amax(1)],
                        )
                        print(
                            "slowest",
                            name,
                            side,
                            "events",
                            *[f"{v:.2f}" if abs(v) < 2000 else "-" for v in samples[samples[:, 15].argmax()]],
                        )
                torch.save(grid.clone(), f"workers_{layer}_{batch}_{mask}.pt")
            else:
                events = selected[0, 32 : 32 + 9 * 16].reshape(9, 16)
            times = (events - events[8, 0]) / 1350
            print(
                f"Timing L{layer} B{batch} mask={mask} experts={ids.unique().numel()} us={us:.3f} W1 ready={times[1,2]:.2f} W1 done={times[5,15]:.2f} W2 done={times[6,15]:.2f}",
                flush=True,
            )
            del step, other, view


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=[27])
    parser.add_argument("--batches", type=int, nargs="+", choices=[8, 16], default=[16])
    parser.add_argument("--masks", type=int, nargs="+", default=[0, 1, 2, 3, 4, 8, 12, 16, 20, 28, 31])
    parser.add_argument("--dual", action="store_true")
    parser.add_argument("--fast-dual", action="store_true")
    parser.add_argument("--passes", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("--stride", type=int, help="Span disjoint rows in a long reference trace")
    parser.add_argument("--workers", action="store_true", help="Time every batched reader and traffic worker")
    parser.add_argument("--stripe-unpack", type=int, choices=range(4), default=0)
    parser.add_argument("--reuse", type=int, choices=(64, 96), default=64)
    args = parser.parse_args()
    if args.fast_dual and not args.dual:
        parser.error("Source-only changes require split experts")
    if args.passes != 4 and not args.dual:
        parser.error("Reduced passes require split weights")
    if args.stripe_unpack and not (args.fast_dual and args.passes == 2):
        parser.error("--stripe-unpack requires --dual --fast-dual --passes 2")
    MoE.batch_unpack = args.stripe_unpack
    MoE.dual_phases = args.passes
    MoE.dual, MoE.fast_dual = args.dual, args.fast_dual
    multi.Group = ProbeGroup
    Wide.direct_unpack = Wide.precise = Wide.accum_update = True
    MoE.correction = MoE.precise = True
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 4),
        trace_region_size=64000000,
        l1_small_size=24576,
        worker_l1_size=worker_l1_size(DEFAULT_RING_KIB),
    )
    try:
        b = Boundary(mesh, wide_fp32=True)
        for layer in args.layers:
            run(mesh, ckpt, b, args, layer)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
