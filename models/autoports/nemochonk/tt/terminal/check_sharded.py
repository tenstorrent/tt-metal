# SPDX-License-Identifier: Apache-2.0
"""Bitwise comparison of sharded decode endpoints with contiguous decode."""

import argparse
from copy import copy
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..batch.wide import Boundary
from ..dense import HIDDEN, flat
from ..probe import traced_us
from ..runtime import Runtime
from . import Embedding, Head
from .check import flat_ranks
from .plan import PRECISIONS, floor_us


def as_paired_stripes(raw):
    """Reindex [192,16,16] native stripe storage into two sets of 8-row faces."""
    return raw.reshape(192, 2, 8, 16).transpose(0, 1).reshape_as(raw)


def check_parallel(mesh, head, boundary, residual, scratch, batch, benchmark):
    serial = copy(head)
    serial.parallel_readout = False
    direct, reference, serial_scratch = serial.bind_with_readout(residual, batch, boundary=boundary)
    parallel, actual = head.bind(residual, batch, scratch=scratch, boundary=boundary)

    native = batch == 16 and head.native_16

    def compare(result, reorder):
        for a, b in zip(normalized, flat_ranks(scratch, batch * HIDDEN), strict=True):
            if reorder:
                b = as_paired_stripes(b)
            assert torch.equal(a.view(torch.int16), b.view(torch.int16)), "changed normalized input"
        for a, b in zip(ttnn.get_device_tensors(reference), ttnn.get_device_tensors(result), strict=True):
            assert torch.equal(ttnn.to_torch(a).view(torch.int32), ttnn.to_torch(b).view(torch.int32)), "changed logits"

    direct()
    normalized = flat_ranks(serial_scratch, batch * HIDDEN)
    parallel()
    compare(actual, native)
    if benchmark:
        before = traced_us(mesh, direct, group=4)
        after = traced_us(mesh, parallel, group=4)
        compare(actual, native)
        print(f"B{batch} serial {before:.3f} us, striped {after:.3f} us, saved {before-after:.3f} us", flush=True)
    if native:
        paired = copy(head)
        paired.native_16 = False
        baseline, paired_logits = paired.bind(residual, batch, scratch=scratch, boundary=boundary)
        baseline()
        compare(paired_logits, False)
        if benchmark:
            paired_us = traced_us(mesh, baseline, group=4)
            compare(paired_logits, False)
            print(
                f"B16 striped 2x8 {paired_us:.3f} us, 1x16 {after:.3f} us, saved {paired_us-after:.3f} us", flush=True
            )
    print(f"B{batch} striped normalization and FP32 logits bitwise equal on all ranks", flush=True)


def check(mesh, emb, head, weights, b, scratch, n, last=None):
    print("sharded endpoint check", n, flush=True)
    rt = Runtime(mesh, sampler=False)
    tokens = rt.zeros(1, 32, unsigned=True)
    res = b.residuals[0]
    lookup = emb.bind(tokens, res, n, boundary=b)
    project, logits = head.bind(res, n, boundary=b, scratch=scratch)
    contiguous = flat(mesh, 9 * n)
    baseline = emb.bind(tokens, contiguous, n)
    direct, expected = head.bind(contiguous, n, scratch=scratch)

    def compare(ids):
        values = weights[ids].unsqueeze(1).expand(n, 3, HIDDEN).flatten()
        for v in flat_ranks(res, values.numel()):
            torch.testing.assert_close(v, values, rtol=0, atol=0)
        for t, ref in zip(ttnn.get_device_tensors(logits), ttnn.get_device_tensors(expected), strict=True):
            assert torch.equal(ttnn.to_torch(t), ttnn.to_torch(ref))

    for step in (0, 1):
        ids = (torch.arange(n) * (16384 + step * 71) + step * 16383) % 262144
        page = torch.zeros(1, 32, dtype=torch.int32)
        page[0, :n] = ids
        rt.put(tokens, page)
        baseline()
        direct()
        if step:
            us = traced_us(mesh, lookup, group=4)
            head_us = traced_us(mesh, project, group=4)
        else:
            lookup()
            project()
        compare(ids)
    if head.parallel_readout:
        check_parallel(mesh, head, b, res, scratch, n, last is None)
        if last is not None:
            # A real layer output supplies three different residual branches.
            fixed = b.alloc(9, last[:n])
            check_parallel(mesh, head, b, fixed, scratch, n, True)
    print(f"B{n} sharded endpoints exact, embedding {us:.3f} us, head {head_us:.3f} us", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batches", type=int, nargs="+", default=[2, 4, 8, 16])
    p.add_argument("--parallel-readout", action="store_true")
    p.add_argument("--native-16", action="store_true", help="Also compare native 16-row sharded projection at B16")
    p.add_argument("--head-precision", choices=PRECISIONS, default="bf16")
    p.add_argument("--goldens", type=Path)
    args = p.parse_args()
    if args.parallel_readout and any(n not in (2, 4, 8, 16) for n in args.batches):
        p.error("Parallel readout needs batches 2, 4, 8 or 16")
    if args.native_16 and (not args.parallel_readout or 16 not in args.batches):
        p.error("--native-16 needs --parallel-readout and a 16-row batch")
    if args.goldens is not None and not args.parallel_readout:
        p.error("--goldens requires --parallel-readout")
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    last = None
    if args.goldens is not None:
        last = torch.load(args.goldens / "layer_70.pt", weights_only=True, map_location="cpu", mmap=True)["output"]
        assert len(last) >= max(args.batches)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        emb = Embedding(mesh, ckpt)
        head = Head(mesh, ckpt, precision=args.head_precision)
        head.parallel_readout = args.parallel_readout
        head.native_16 = args.native_16
        print(f"Head {args.head_precision}, DRAM floor {floor_us(head.stripes):.3f} us", flush=True)
        b = Boundary(mesh)
        scratch = b.projection
        for n in args.batches:
            check(mesh, emb, head, ckpt.raw("tok_embeddings.weight"), b, scratch, n, last)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
