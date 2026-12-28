# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Attribute inherited error by replaying the first 1,047,552 rows from different residuals."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from .max_context import Inputs
from .max_intrinsic import measure
from .max_later import ROWS, TOTAL, emit
from .max_reconstruct import load

START = TOTAL - ROWS
CUTS = (-1, 0, 4, 5, 11)


class Errors:
    def __init__(self, d, cut):
        self.cut = cut
        self.data = {}
        for i in (4, 5, 11, 12, 18):
            if i <= cut:
                continue
            path = d.tree / ("exact" if i == 4 else "middle") / f"full{i}.pt"
            ref = load(path)
            assert ref.shape == (TOTAL, 2688) and ref.dtype == torch.float32
            assert torch.equal(d.hidden(i), ref[-ROWS:])
            self.data[i] = (ref, torch.full((START, 2), torch.nan))

    def observe(self, i, output, start):
        if i not in self.data:
            return
        import ttnn

        ref, dest = self.data[i]
        actual = ttnn.to_torch(ttnn.get_device_tensors(output)[0]).reshape(ROWS, 2688)
        assert actual.dtype == torch.float32
        rows = slice(start, start + ROWS)
        dest[rows, 0] = (actual - ref[rows]).square().sum(1)
        dest[rows, 1] = ref[rows].square().sum(1)

    def report(self):
        for i, (_, values) in self.data.items():
            assert values.isfinite().all()
            num, den = values.double().unbind(1)
            ratio = (num / den).sqrt()
            large = ratio > 0.01
            emit(
                "trajectory",
                cut=self.cut,
                layer=i,
                rel=float((num.sum() / den.sum()).sqrt()),
                median=float(ratio.median()),
                p95=float(ratio.quantile(0.95)),
                large=int(large.sum()),
                energy=float(num[large].sum() / num.sum().clamp_min(1e-20)),
                worst=int(ratio.argmax()),
                peak=float(ratio.max()),
            )
            with Path(f"error-{self.cut}-{i}.pt").open("xb") as f:
                torch.save(values, f)


def initial_attention(p, x, layer):
    """Enter at layer 5 or 12 without embedding lookup on an already projected input."""
    from ..tt import attention_prefill, prompt_projection

    m = p.model
    z, mixed = p._operands(layer)
    prompt_projection.project(m.mesh, x, layer, z)
    attention_prefill.run(m.mesh, z, mixed, layer["aux"], m.meta, m.table, ROWS, paired_output=True)
    prompt_projection.post(m.mesh, x, mixed, layer, p.buffers[1], p.collective)
    return p.buffers[1]


def sweep(a, d, mesh):
    import ttnn

    from ..tt import attention, fold
    from ..tt.collective import CollectivePool
    from ..tt.layer import Weights, upload
    from ..tt.model import host_tensor, load_layer
    from ..tt.prompt import Prompt
    from ..tt.sampler import Sampler
    from ..tt.test_wide_prompt import cache_state

    pool = CollectivePool(mesh, prompt_pairs=True)
    sampler = Sampler(mesh)
    emit("l1", tp=pool.buf.buffer_address(), recv=sampler.recv.buffer_address())
    weights = Weights(a.weights)
    pattern = json.loads((weights.path / "config.json").read_text())["hybrid_override_pattern"]
    full = []
    for i, kind in enumerate(pattern[:19]):
        layer = load_layer(mesh, weights, i, kind, 3)
        if kind == "*":
            assert i in (5, 12) and i in attention.split_keys() and i in attention.split_values()
            layer["aux"] = attention.prepare(mesh, 8192 + 24, 128, split_key=True, split_value=True, index=i)
        full.append(layer)
        ttnn.synchronize_device(mesh)
        emit("loaded", layer=i)

    def buffer(data):
        return ttnn.to_device(host_tensor(mesh, data), mesh)

    table = torch.zeros(16, 8192, dtype=torch.int32)
    table[0].copy_(torch.arange(1, 8193))
    m = SimpleNamespace(
        mesh=mesh,
        ring_pool=pool,
        residual_dtype=ttnn.float32,
        layers=full,
        meta=buffer(torch.zeros(1, 32, dtype=torch.int32)),
        table=buffer(table),
        folded=None,
    )
    p = Prompt(m, ROWS)
    assert p.fused_tp
    results = {}
    for cut in a.cuts:
        err = Errors(d, cut)
        first = cut + 1
        is_attn = pattern[first] == "*"
        start = first + int(is_attn)
        m.layers = full[start:]
        assert start == 0 or pattern[start] == "E"
        if cut == -1:
            m.embeddings = []
            for part in weights["backbone.embeddings.weight"].chunk(8):
                m.embeddings.append(buffer(part.reshape(-1, 32).clone()))
                ttnn.synchronize_device(mesh)
            m.folded = fold.upload_tables(mesh, weights.path)
            source = d.gold["tokens"].int()
        else:
            root = "exact" if cut <= 4 else "middle"
            source = load(d.tree / root / f"full{cut}.pt")
            assert torch.equal(source[-ROWS:], d.hidden(cut))
        assert len(source) == TOTAL
        emit("begin", cut=cut)
        for n, xx in enumerate(source[:START].split(ROWS)):
            pos = n * ROWS
            fields = torch.full((1, 32), -1, dtype=torch.int32)
            fields[0, :7] = torch.tensor([0, pos, ROWS, 0, 0, 0, 0])
            ttnn.copy_host_to_device_tensor(host_tensor(mesh, fields), m.meta)
            if cut == -1:
                ttnn.copy_host_to_device_tensor(host_tensor(mesh, xx.reshape(-1, 32)), p.ids)
            else:
                inp = upload(mesh, xx, dtype=ttnn.float32)
                if is_attn:
                    inp = initial_attention(p, inp, full[first])
                    err.observe(first, inp, pos)
                m.embeddings = [inp]
            p.wide_forward(False, lambda idx, out: err.observe(start + idx, out, pos))
            if (n + 1) % 128 == 0:
                emit("progress", cut=cut, tokens=pos + ROWS)
        ttnn.synchronize_device(mesh)
        assert pos + ROWS == START
        for i in range(first, 19):
            if pattern[i] != "M":
                continue
            pair = tuple(u.clone() for u in cache_state(full[i], 1))
            assert all(t.isfinite().all() for t in pair)
            if cut == -1:
                original = load(a.captures / f"state-{i}.pt")
                for got, true in zip(pair, original, strict=True):
                    assert torch.equal(got, true), i
                emit("exact", layer=i)
            elif i >= 14:
                results[f"after{cut}", i] = pair
                with Path(f"after{cut}-{i}.pt").open("xb") as f:
                    torch.save(pair, f)
        err.report()
        m.folded = None
        del err, source
        emit("complete", cut=cut)
    return results


@torch.inference_mode()
def main(a):
    import ttnn

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    d = Inputs(a)
    assert len(set(a.cuts)) == len(a.cuts)
    ttnn.set_fabric_config(ttnn.FabricConfig.FABRIC_1D_RING)
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        worker_l1_size=ttnn.device.get_max_worker_l1_unreserved_size() - 160 * 1024,
        l1_small_size=24576,
        trace_region_size=16000000,
    )
    try:
        results = sweep(a, d, mesh)
    finally:
        ttnn.close_mesh_device(mesh)
    measure(d, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("later", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("--cuts", nargs="+", type=int, choices=CUTS, default=CUTS)
    main(p.parse_args())
