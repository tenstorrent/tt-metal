# SPDX-License-Identifier: Apache-2.0
"""Prompt endpoints on TP4. Compare arbitrary prompt offsets with real decode and FP32."""

import argparse
from pathlib import Path

import torch

import ttnn

from ...reference.fp32 import Checkpoint, snapshot_path
from ..dense import HIDDEN, flat
from ..gdp.check_connection import upload
from ..probe import traced_us
from ..runtime import Runtime
from . import Embedding, Head
from .check import compare
from .prompt import bind_embedding


def embedding_rows(mesh, ckpt, rows, links):
    emb = Embedding(mesh, ckpt)
    table = ckpt.raw("tok_embeddings.weight")
    rt = Runtime(mesh, sampler=False)
    capacity = max(rows)
    tokens = rt.zeros((capacity + 31) // 32, 32, unsigned=True)
    # Guard every active range with three zero residual rows.
    res = upload(mesh, torch.zeros(3 * (capacity + 1), HIDDEN))
    for n in rows:
        print("prompt embedding", n, flush=True)
        op = bind_embedding(emb, tokens, res, n, links=links)
        control = bind_embedding(emb, tokens, res, n, links=1) if links == 2 else None
        slots = torch.zeros(tuple(tokens.shape), dtype=torch.int32)
        ids = torch.arange(n)
        boundary = (ids % 16) * 16384 + ((ids // 16) % 2) * 16383
        slots.flatten()[:n] = boundary
        rt.put(tokens, slots)
        op()

        def check():
            expected = table[slots.flatten()[:n].long()].repeat_interleave(3, dim=0)
            for t in ttnn.get_device_tensors(res):
                actual = ttnn.to_torch(t)
                torch.testing.assert_close(actual[: 3 * n], expected, rtol=0, atol=0)
                assert not torch.count_nonzero(actual[3 * n :])

        check()
        slots.flatten()[:n] = (ids * 71691 + 7329) % 262144
        rt.put(tokens, slots)
        us = traced_us(mesh, op, group=4)
        check()
        print(f"embedding {n} eager and replay exact, {us:.3f} us", flush=True)
        if control:
            slots.flatten()[:n] = (ids * 93791 + 9201) % 262144
            rt.put(tokens, slots)
            control()
            check()
            slots.flatten()[:n] = (ids * 71691 + 7329) % 262144
            rt.put(tokens, slots)
            serial = traced_us(mesh, control, group=4)
            check()
            print(
                f"embedding {n} one link {serial:.3f} us, candidate {us:.3f} us, saved {serial-us:.3f} us", flush=True
            )


def check_head(mesh, ckpt, goldens, positions):
    print("upload projection", flush=True)
    head = Head(mesh, ckpt)
    print("loading reference", flush=True)
    last = torch.load(goldens / "layer_70.pt", weights_only=True, mmap=True)["output"]
    teacher = torch.load(goldens / "logits.pt", weights_only=True, mmap=True)
    assert torch.equal(teacher["positions"], torch.arange(len(last)))
    print("upload prompt residuals", len(last), flush=True)
    prompt = upload(mesh, last.reshape(-1, HIDDEN))

    def gather(logits):
        return torch.cat([ttnn.to_torch(t).reshape(1, 65536) for t in ttnn.get_device_tensors(logits)], dim=1)

    saved = {}
    for p in positions:
        print("prompt projection offset", p, flush=True)
        project, output = head.bind(prompt, offset=p)
        decode, single = head.bind(flat(mesh, 9, last[p]))
        project()
        decode()
        actual = gather(output)
        saved[p] = actual
        assert torch.equal(actual, gather(single)), "prompt and decode logits diverge"
        ref = teacher["logits"][p : p + 1]
        assert compare("logits", actual, ref)
        kl = (ref.softmax(-1) * (ref.log_softmax(-1) - actual.log_softmax(-1))).sum()
        margin = ref.topk(2).values
        assert kl < 0.001 and (actual.argmax() == ref.argmax() or margin[0, 0] - margin[0, 1] < 0.1)
        us = traced_us(mesh, project, group=4)
        assert torch.equal(actual, gather(output))
        print(f"prompt head {p} KL={kl:.7f} {us:.3f} us, identical to decode and replay", flush=True)

    rt = Runtime(mesh, sampler=False)
    metadata = rt.zeros(1, 32)
    dynamic, timed_output = head.bind(prompt, metadata=metadata)
    dynamic()
    rt.sync()
    trace = rt.capture(dynamic)

    try:
        for p, actual in saved.items():
            for length in [0, 1] if p == 0 else [p + 1]:
                words = torch.zeros(1, 32, dtype=torch.int32)
                words[0, :3] = torch.tensor([170000, 7, length])
                rt.put(metadata, words)
                rt.replay(trace)
                assert torch.equal(actual, gather(timed_output)), "trace chose the wrong prompt row"
        print("metadata-selected projection exact", list(saved), flush=True)
    finally:
        rt.release(trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 7, 31, 32, 33, 127, 128])
    parser.add_argument("--links", type=int, choices=[1, 2], default=1)
    parser.add_argument("--positions", type=int, nargs="+", default=[0, 17, 127, 511])
    parser.add_argument("--part", choices=["embedding", "head", "both"], default="both")
    args = parser.parse_args()
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        if args.part != "head":
            embedding_rows(mesh, ckpt, sorted(args.rows), args.links)
        if args.part != "embedding":
            check_head(mesh, ckpt, args.goldens, args.positions)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
