# SPDX-License-Identifier: Apache-2.0
"""Separate the effect of wide prompt execution from sequential B1 decode.

A diagnostic run never replaces a session score. Replay from a single
prefilled token and compare every scorable output. At the positions with
largest KL in the original replay, inspect intermediate residuals with
the same bound programs. Require logits from the instrumented cold replay
to match the original trace for the entire continuation.
"""

import json
from pathlib import Path
from unittest.mock import patch

import torch

from ..reference.score import score
from ..reference.trace_diff import layer_rows
from .session import admit


def largest(reference, session, mask, count):
    """Choose outputs using the original result, excluding its prefill decision."""
    pos = reference["positions"]
    if not torch.equal(pos, session["positions"]):
        raise ValueError("Teacher positions changed")
    active = torch.where(mask[pos] & (pos != pos[0]))[0]
    if not len(active):
        raise ValueError("No scorable decode positions")
    divergences = []
    for idx in active.split(8):
        p = reference["logits"][idx].double().log_softmax(-1)
        q = session["logits"][idx].double().log_softmax(-1)
        divergences.append((p.exp() * (p - q)).sum(-1))
    kl = torch.cat(divergences)
    assert torch.isfinite(kl).all()
    top = kl.topk(min(count, len(active))).indices
    return {int(pos[active[j]]): float(kl[j]) for j in top}


class Observer:
    def __init__(self, generator):
        self.gen = generator
        self.binding = generator.bindings[1]
        self.ops = self.binding.forward.programs
        self.path = generator.model.residual_path(1)
        assert len(self.ops) == 74 and len(self.path) == 73

    def __call__(self):
        import ttnn

        from ..tt.dense import ring
        from ..tt.moe import MoE
        from ..tt.trace_long import host

        self.rows = []
        self.routes = {}
        self.ops[0]()
        for index, (op, dst) in enumerate(zip(self.ops[1:-1], self.path[1:], strict=True)):
            op()
            self.gen.runtime.sync()
            shards = [
                ring.tile_rows_to_flat(ttnn.to_torch(part), 9216).float().view(3, 3072)
                for part in ttnn.get_device_tensors(dst)
            ]
            assert len(shards) == 4 and torch.isfinite(shards[0]).all(), index
            assert all(torch.equal(shards[0], x) for x in shards[1:]), index
            self.rows.append(shards[0].clone())
            if self.gen.model.pattern[index] == "E":
                views = self.gen.model.moe_exchange._buffers
                selected = views[5, 1]
                replicas = [
                    ring.tile_rows_to_flat(ttnn.to_torch(t), 1024).reshape(1024).view(torch.int32)[:10].clone()
                    for t in ttnn.get_device_tensors(selected)
                ]
                assert len(replicas) == 4 and all(torch.equal(r, replicas[0]) for r in replicas[1:])
                validate_ids(replicas[0])
                parts = 3 if MoE.gate_fraction else 2 if MoE.correction else 1
                shortcut = host(views[1, 3 * parts], 3072 * parts)[-6144:]
                self.routes[index] = dict(
                    selected=replicas[0], scores=host(views[4, 1], 1024).view(torch.float32), shortcut=shortcut
                )
        self.ops[-1]()


def one(model, x, table, i, trace):
    return model.decode_forward(
        tokens=x[i : i + 1].reshape(1, 1),
        start_pos=[i],
        page_table=table,
        kv_cache=model.cache,
        enable_trace=trace,
        read_from_device=True,
        reload_inputs=True,
        reload_page_table=False,
        reload_sampling_params=False,
        reset_sampling_state=False,
    )[0, 0]


def validate_ids(ids):
    if ids.shape != (10,) or ids.unique().numel() != 10 or ids.min() < 0 or ids.max() >= 512:
        raise ValueError(f"Invalid decode route {ids}")


def replay(model, case, table, chunk, positions, ordinary, routes=None):
    x, start = case.inputs, case.start
    observer = Observer(model.generator)
    logits = torch.empty_like(case.reference["logits"])
    prefix = start + 1 if ordinary else 1
    first = admit(model, x[:prefix], table, 0, chunk, True)
    if ordinary:
        logits[0] = first
    layers = {}
    for i in range(prefix, len(x)):
        if i > prefix and (i - prefix) % 1024 == 0:
            print("ingress replay", case.name, "completed", i - prefix, "of", len(x) - prefix, flush=True)
        if i in positions:
            with patch.object(observer.binding, "forward", observer):
                z = one(model, x, table, i, False)
            layers[i] = torch.stack(observer.rows)
            if routes is not None:
                assert len(observer.routes) == 28
                # Match route_diff.project. Expert program j+1 uses the
                # residual before attention j, produced by j-1.
                routes[i] = {
                    j: dict(output=value, **observer.routes.get(j, {})) for j, value in enumerate(observer.rows)
                }
            print("observed", case.name, ordinary, i, flush=True)
        else:
            z = one(model, x, table, i, True)
        if i >= start:
            logits[i - start] = z
    model.release_request(0)
    assert layers.keys() == positions.keys() and torch.isfinite(logits).all()
    return dict(input_ids=x, logits=logits, positions=torch.arange(start, len(x))), layers


def relative(x, y):
    return ((x - y).flatten(2).norm(dim=-1) / y.flatten(2).norm(dim=-1)).tolist()


def hidden(folder, pattern, positions, cold, single):
    a = torch.stack([cold[p] for p in positions])
    b = torch.stack([single[p] for p in positions])
    expected = []
    for i, kind in enumerate(pattern):
        if kind in "M*":
            layer = torch.load(folder / f"layer_{i:02d}.pt", mmap=True, weights_only=True, map_location="cpu")
        key = "post_attention" if kind in "M*" else "output"
        expected.append(layer[key][layer_rows(layer, positions)])
    target = torch.stack(expected, 1)
    assert target.shape == a.shape == b.shape
    return dict(positions=list(positions), cold=relative(a, target), single=relative(b, target), between=relative(a, b))


@torch.inference_mode()
def check(model, directory, case, chunk, count, output=Path(".")):
    previous = torch.load(output / f"session_{case.name}.pt", mmap=True, weights_only=True, map_location="cpu")
    assert torch.equal(case.inputs, previous["input_ids"])
    positions = largest(case.reference, previous, case.mask, count)
    gen = model.generator
    table = (1 + torch.randperm(gen.pages - 1, generator=torch.Generator().manual_seed(173), dtype=torch.int32))[None]
    one_routes, cold_routes = {}, {}
    single, b = replay(model, case, table, chunk, positions, False, one_routes)
    result = dict(largest=positions, single=score(case.reference, single, case.mask))
    torch.save(single, output / f"ingress_{case.name}.pt")
    print("single token prefix", case.name, result["single"]["all"], flush=True)
    cold, a = replay(model, case, table, chunk, positions, True, cold_routes)
    assert torch.equal(cold["logits"].view(torch.int32), previous["logits"].view(torch.int32))
    result["cold"] = score(case.reference, cold, case.mask)
    result["layers"] = hidden(directory, gen.model.pattern, positions, a, b)
    for mode, rows in (("cold", cold_routes), ("single", one_routes)):
        torch.save(rows, output / f"routes_{mode}_{case.name}.pt")
    torch.save(dict(cold=a, single=b), output / f"hidden_{case.name}.pt")
    (output / f"ingress_{case.name}.json").write_text(json.dumps(result, indent=2) + "\n")
    print("cold trace exact", case.name, len(cold["logits"]), flush=True)
