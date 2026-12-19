# SPDX-License-Identifier: Apache-2.0
"""Check the standalone endpoints on all four ranks, including replay."""

import argparse
from copy import copy
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ...reference.fp32 import Checkpoint, read, snapshot_path
from ..dense import HIDDEN, flat, ring
from ..output_stream import STREAMS
from ..probe import traced_us
from . import Embedding, Head
from .plan import PRECISIONS, floor_us


def flat_ranks(tensor, elements):
    return [ring.tile_rows_to_flat(ttnn.to_torch(t), elements) for t in ttnn.get_device_tensors(tensor)]


def check_embedding(mesh, layer, ids, ref):
    batch = len(ids)
    slots = torch.zeros(1, 32, dtype=torch.int32)
    slots[0, :batch] = ids
    tokens = ttnn.from_torch(
        slots,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    res = flat(mesh, 9 * batch)
    op = layer.bind(tokens, res, batch)
    expected = ref[ids].unsqueeze(1).expand(batch, 3, HIDDEN).flatten()
    op()
    for v in flat_ranks(res, expected.numel()):
        torch.testing.assert_close(v, expected, rtol=0, atol=0)
    us = traced_us(mesh, op, group=8)
    for v in flat_ranks(res, expected.numel()):
        torch.testing.assert_close(v, expected, rtol=0, atol=0)
    print(f"embedding B{batch} exact on all ranks, {us:.3f} us", flush=True)


def compare(name, actual, expected):
    actual, expected = actual.double(), expected.double()
    xy = (actual * expected).sum(1)
    gain = xy / expected.square().sum(1)
    rel = (actual - expected).norm(dim=1) / expected.norm(dim=1)
    pcc = F.cosine_similarity(actual - actual.mean(1, True), expected - expected.mean(1, True))
    print(f"{name} min PCC={pcc.min():.7f} max rel={rel.max():.6f} gain={gain.min():.6f}..{gain.max():.6f}")
    return bool(pcc.min() > 0.999 and rel.max() < 0.02 and (gain - 1).abs().max() < 0.01)


def check_head(mesh, head, ckpt, pos, last, logits, *, benchmark, streams=()):
    batch = len(pos)
    print("head positions", pos, flush=True)
    res = flat(mesh, 9 * batch, last[pos])
    op, out, x = head.bind_with_readout(res, batch)
    op()
    rows = min(batch, 8)
    packed = flat_ranks(x, HIDDEN * batch)
    assert len(packed) == 4 and all(torch.equal(t, packed[0]) for t in packed[1:])
    hidden = packed[0].reshape(-1, 96, 2, rows, 16).permute(0, 3, 1, 2, 4).reshape(batch, HIDDEN)
    expected = read(last[pos], ckpt("wide_residual_readout.read_logit"), ckpt("norm.weight"))
    good = compare("readout", hidden.float(), expected)

    def gather():
        return torch.cat([ttnn.to_torch(t).reshape(batch, 65536) for t in ttnn.get_device_tensors(out)], 1)

    actual = gather()
    ref = logits[pos]
    good &= compare("logits", actual, ref)
    kl = F.kl_div(actual.log_softmax(-1), ref.log_softmax(-1), reduction="none", log_target=True).sum(1)
    agree = actual.argmax(1) == ref.argmax(1)
    print(
        f"KL mean={kl.mean():.7f} p95={kl.quantile(0.95):.7f} max={kl.max():.7f} top1={agree.sum()}/{batch}", flush=True
    )
    margin = ref.topk(2).values
    assert good and kl.max() < 0.001 and (agree | (margin[:, 0] - margin[:, 1] < 0.1)).all()
    if benchmark:
        us = traced_us(mesh, op, group=4)
        assert torch.equal(gather(), actual)
        print(f"head B{batch} {us:.3f} us, weights {floor_us(head.stripes)/us:.2%} DRAM, replay identical", flush=True)
        for name in streams:
            other = copy(head)
            other.weight_stream = name
            alternate, result, scratch = other.bind_with_readout(res, batch)
            alternate()
            for iteration in range(2):
                if iteration:
                    trial = traced_us(mesh, alternate, group=4)
                assert all(
                    torch.equal(a.view(torch.int16), b.view(torch.int16))
                    for a, b in zip(packed, flat_ranks(scratch, HIDDEN * batch), strict=True)
                )
                joined = torch.cat([ttnn.to_torch(t).reshape(batch, 65536) for t in ttnn.get_device_tensors(result)], 1)
                assert torch.equal(joined.view(torch.int32), actual.view(torch.int32)), (name, iteration)
            print(
                f"stream B{batch} {name} {trial:.3f} us, weights {floor_us(other.stripes)/trial:.2%} DRAM, exact",
                flush=True,
            )
    return actual


def main():
    p = argparse.ArgumentParser()
    p.add_argument("goldens", type=Path)
    p.add_argument("--positions", type=int, nargs="+", default=[0, 17, 235, 511])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    p.add_argument("--readers", type=int, default=4)
    p.add_argument("--head-precision", choices=PRECISIONS, default="bf16")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--part", choices=["embedding", "head", "both"], default="both")
    p.add_argument("--streams", nargs="+", choices=tuple(STREAMS), default=())
    a = p.parse_args()
    if a.streams and (a.part == "embedding" or a.head_precision != "bfp8"):
        p.error("--streams requires the BFP8 head")
    if a.feedback and a.part != "both":
        p.error("--feedback needs both endpoints")
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())

    def load(name):
        return torch.load(a.goldens / f"{name}.pt", map_location="cpu", weights_only=True, mmap=True)

    ids = load("tokens")["input_ids"]
    last = load("layer_70")["output"]
    gold = load("logits")
    assert torch.equal(gold["positions"], torch.arange(len(last)))
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        if a.part != "head":
            print("upload embedding", flush=True)
            embed = Embedding(mesh, ckpt)
            print("embedding uploaded", flush=True)
            table = ckpt.raw("tok_embeddings.weight")
            for batch in a.batches:
                check_embedding(mesh, embed, ids[:batch], table)
                if batch == 16:
                    start = torch.arange(16) * 16384
                    check_embedding(mesh, embed, start, table)
                    check_embedding(mesh, embed, (start + 16383).flip(0), table)
            if not a.feedback:
                del embed
        if a.part != "embedding":
            print("upload head", flush=True)
            head = Head(mesh, ckpt, a.readers, precision=a.head_precision)
            print(f"Head {a.head_precision}, DRAM floor {floor_us(head.stripes):.3f} us", flush=True)
            first = None
            for batch in a.batches:
                tests = [[i] for i in a.positions] if batch == 1 else [list(range(batch))]
                for i, pos in enumerate(tests):
                    actual = check_head(
                        mesh, head, ckpt, pos, last, gold["logits"], benchmark=i == 0, streams=a.streams
                    )
                    if pos[0] == 0:
                        if first is None:
                            first = actual[0].clone()
                        else:
                            assert torch.equal(first, actual[0]), "batch changed the first row"
            if a.feedback:
                from .feedback import validate

                for batch in a.batches:
                    validate(mesh, head, embed, last, table, batch)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
