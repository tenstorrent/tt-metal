# SPDX-License-Identifier: Apache-2.0
"""Inject checkpoint residuals into the service's already bound programs, one layer at a time."""

import json

import torch

import ttnn

from .dense import ring


def write_input(runtime, dst, x, tiled):
    if tiled:
        pages = dst.shape[-1] // 32
        packed = ring.flat_to_tile_rows(x.contiguous(), pages).reshape(tuple(dst.shape))
        host = ttnn.from_torch(packed, dtype=dst.dtype, layout=ttnn.TILE_LAYOUT, mesh_mapper=runtime.mapper)
        ttnn.copy_host_to_device_tensor(host, dst)
    else:
        rows = dst.shape[0] // 3
        if len(x) != rows:
            # Match the persistent flat buffer, including unused pages.
            padded = x.new_zeros((rows, 3, 3072))
            padded[: len(x)] = x
            x = padded
        runtime.put(dst, x.view(-1, 3072))


def evaluate(dst, target, tiled):
    def read(shard):
        data = ttnn.to_torch(shard)
        if tiled:
            return ring.tile_rows_to_flat(data, target.numel()).view_as(target)
        return data.view(-1, 3, 3072)[: len(target)]

    shards = ttnn.get_device_tensors(dst)
    assert len(shards) == 4
    first = read(shards[0])
    same = all(torch.equal(first, read(rank)) for rank in shards[1:])
    x, y = first.float().flatten(), target.contiguous().view(-1)
    pcc = torch.corrcoef(torch.stack((x, y)))[0, 1].item()
    rel = ((x - y).norm() / y.norm()).item()
    gain = (x.dot(y) / y.dot(y)).item()
    passed = same and pcc > 0.999 and rel < 0.04 and abs(gain - 1) < 0.02
    return dict(same=same, pcc=pcc, relative=rel, gain=gain, passed=passed)


def check(adapter, folder, tokens, lengths):
    g = adapter.generator
    m, runtime = g.model, g.runtime
    prompt = m.prompt
    paths = {}
    for batch, binding in g.bindings.items():
        paths[f"B{batch}"] = (batch, m.residual_path(batch), binding.forward.programs[1:-1])
    for length in lengths:
        paths[f"T{length}"] = (
            length,
            [prompt.residuals[i % 3] for i in range(len(m.pattern) + 1)],
            prompt.bindings[length].programs[1:],
        )
    results = []
    for name, (count, residuals, ops) in paths.items():
        decode = name.startswith("B")
        if decode:
            # Independent live users with separate pages and state slots.
            # At position zero every user sees the first reference row.
            g._prepare_warmup(g.bindings[count])
        else:
            pages = torch.arange(1, 1 + (count + 31) // 32, dtype=torch.int32)[None]
            runtime.put(prompt.table, g._table(pages, 1, 1))
            prompt.inputs(tokens[:count], 0, 0)
        for i, (kind, op) in enumerate(zip(m.pattern, ops, strict=True)):
            mixer = kind in "M*"
            if mixer:
                gold = torch.load(folder / f"layer_{i:02d}.pt", map_location="cpu", mmap=True, weights_only=True)

            def rows(key):
                x = gold[key]
                assert x.dtype == torch.float32 and x.shape[1:] == (3, 3072)
                if decode:
                    return x[:1].expand(count, -1, -1)
                assert len(x) >= count
                return x[:count]

            # The mixer input still lives in residuals[i-1] when the
            # expert program consumes it as its second input. Preserve
            # the preceding GDP program's weight prefetch as well.
            write_input(runtime, residuals[i], rows("input" if mixer else "post_attention"), decode)
            op()
            runtime.sync()
            metrics = evaluate(residuals[i + 1], rows("post_attention" if mixer else "output"), decode)
            item = dict(path=name, index=i, kind=kind, **metrics)
            print("layer reference", json.dumps(item), flush=True)
            results.append(item)
    failed = [(r["path"], r["index"]) for r in results if not r["passed"]]
    assert len(results) == len(paths) * 72
    if failed:
        raise AssertionError(f"Residual mismatch in {failed}")
    print("verified layer outputs", len(results), flush=True)
