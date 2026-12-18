# SPDX-License-Identifier: Apache-2.0
"""Check the shared prefill projections, norms, paged cache and DSA against FP32."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import ttnn

from ....reference.fp32 import Checkpoint, snapshot_path
from ...attention import Attention, upload
from ...gdp.mixer import ProjectionPair
from ...mixer import Mixer
from ..cache import pack_index, unpack_index
from ..check import compare, projections
from .stage import DSA, allocate


def ranks(tensor, rows, width):
    return [ttnn.to_torch(t).reshape(-1, width)[:rows].float() for t in ttnn.get_device_tensors(tensor)]


def exercise(mesh, pair, w, gold, data, start, rows, repeats, exchange):
    end = start + rows
    assert 0 <= start < end <= len(gold["attention_input"])
    print("prefill projections + DSA", start, end)
    q, kv, iq, ik, mix = data
    live = torch.arange(start, end)
    x = upload(mesh, gold["attention_input"][live])
    keys = F.linear(gold["attention_input"][live], w("indexer.wk.weight"))
    expected = torch.cat([kv[live], F.pad(iq[live].flatten(1), (0, 64)), keys, F.pad(mix[live], (0, 60))], dim=1)
    pages = -(-end // 32)
    order = torch.randperm(pages)
    slots = (32 * order[:, None] + torch.arange(32)).flatten()
    table = upload(mesh, F.pad(order, (0, -pages % 16)).int()[None])
    pos = upload(mesh, torch.full((1, 32), start, dtype=torch.int32))
    cache = []
    for src in (kv, ik):
        state = torch.full((pages * 32, src.shape[-1]), torch.nan, dtype=torch.bfloat16)
        state[slots[:start]] = src[:start].bfloat16()
        cache.append(upload(mesh, pack_index(state) if src is ik else state))
    pair.stage.cache = (pos, table, *cache, 32)
    passed = True
    if exchange is None:
        op, projected, mixed, partial = pair.bind(x, rows)
        op()
        for rank, proj in enumerate(ranks(projected, rows, 2304)):
            qq = q[live, 4 * rank : 4 * rank + 4].flatten(1)
            passed &= compare(f"rank {rank} q", proj[:, :1024], qq)
            for name, left, right in (
                ("kv", 0, 512),
                ("index query", 512, 1024),
                ("index key", 1088, 1216),
                ("weights", 1216, 1220),
            ):
                passed &= compare(f"rank {rank} {name}", proj[:, left + 1024 : right + 1024], expected[:, left:right])
            torch.testing.assert_close(proj[:, 2048:2112], torch.zeros_like(proj[:, 2048:2112]), rtol=0, atol=0)
            torch.testing.assert_close(proj[:, 2244:], torch.zeros_like(proj[:, 2244:]), rtol=0, atol=0)
        k, v = kv[:end].chunk(2, dim=1)
        logits = (q[live] @ k.T) / 16
        logits.masked_fill_(torch.arange(end)[None, None, :] > live[:, None, None], -torch.inf)
        heads = logits.softmax(-1) @ v
        passed &= compare("all heads", torch.cat(ranks(mixed, rows, 1024), dim=1), heads)
        first = ranks(partial, rows, 3072)
        passed &= compare("projection sum", sum(first), gold["attention_output"][live])
        output_rows = rows
    else:
        res = upload(mesh, gold["input"][live].reshape(-1, 3072))
        output_rows = 3 * rows
        partial = allocate(mesh, output_rows, 3072)
        op, normalized, update = pair.bind_wide(exchange, res, partial, rows)
        op()
        first = ranks(partial, output_rows, 3072)
        for name, copies, target in (
            ("RMSNorm", ranks(normalized, rows, 3072), gold["attention_input"][live]),
            ("attention update", ranks(update, rows, 3072), gold["attention_output"][live]),
            ("wide residual", first, gold["post_attention"][live]),
        ):
            for value in copies:
                torch.testing.assert_close(value, copies[0], rtol=0, atol=0)
            passed &= compare(name, copies[0], target)
    for name, buf, src in zip(("kv", "normalized key"), cache, (kv, ik)):
        copies = ranks(buf, len(slots), src.shape[-1])
        if src is ik:
            copies = [unpack_index(k) for k in copies]
        for copy in copies:
            torch.testing.assert_close(copy, copies[0], rtol=0, atol=0, equal_nan=True)
        torch.testing.assert_close(copies[0][slots[:start]], src[:start].bfloat16().float(), rtol=0, atol=0)
        assert copies[0][slots[end:]].isnan().all()
        passed &= compare("cache " + name, copies[0][slots[live]], src[live])
    ttnn.synchronize_device(mesh)
    before = time.perf_counter()
    for _ in range(repeats):
        op()
    ttnn.synchronize_device(mesh)
    elapsed = (time.perf_counter() - before) / repeats
    print(f"DSA with projections {elapsed*1e3:.4f} ms, {elapsed*1e6/rows:.4f} us/token")
    for actual, target in zip(ranks(partial, output_rows, 3072), first):
        torch.testing.assert_close(actual, target, rtol=0, atol=0)
    assert passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("goldens", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[5])
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 128, 257])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--wide", action="store_true")
    a = parser.parse_args()
    torch.manual_seed(137)
    torch.set_num_threads(4)
    ckpt = Checkpoint(snapshot_path())
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(1, 4), trace_region_size=64000000, l1_small_size=24576)
    try:
        exchange = None
        if a.wide:
            from ...gdp.connection import Exchange

            exchange = Exchange(mesh)
        for idx in a.layers:
            print("DSA layer", idx)
            gold = torch.load(a.goldens / f"layer_{idx:02d}.pt", weights_only=True, mmap=True)

            def w(key):
                return ckpt(f"layers.{idx}.attention." + key)

            decode = Mixer(mesh, ckpt, idx, Attention, readers=3)
            pair = ProjectionPair(decode, DSA(mesh, w))
            data = projections(gold["attention_input"], w)
            for rows in a.rows:
                exercise(mesh, pair, w, gold, data, a.start, rows, a.repeats, exchange)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
