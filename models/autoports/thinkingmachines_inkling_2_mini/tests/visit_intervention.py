# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure propagation by restoring FP32 hidden states after the first N visits."""

import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ..reference.metrics import compare
from ..tt.decoder.variants import schedule
from ..tt.hybrid_layout import GROUPS
from ..tt.roofline import VISITS


def fixture(root, corpus):
    golden = root / ("tail32k" if corpus == "long" else corpus)

    def load(path, name):
        return torch.load(path / (name + ".pt"), map_location="cpu", mmap=True, weights_only=True)

    ids, positions, mask, logits = [load(root / corpus, name) for name in ("ids", "positions", "mask", "logits")]
    start = 32768 if corpus == "long" else 0
    n = len(ids) - start
    expected = torch.arange(start - int(bool(start)), len(ids))
    assert torch.equal(positions, expected)
    hidden, choices = [], []
    for v, index in enumerate(VISITS):
        d = load(golden, f"layer_{v:02d}")
        assert d["layer"] == index and d["visit"] == v and d.get("start", 0) == start
        assert tuple(d["output"].shape) == (n, 2304) and tuple(d["router_ids"].shape) == (n, 8)
        assert d["output"].dtype == torch.float32 and torch.isfinite(d["output"]).all()
        hidden.append(F.pad(d["output"], (0, 0, 0, (-n) % 32)))
        choices.append(d["router_ids"].sort(dim=1).values)
    return ids, positions, mask, logits, hidden, torch.stack(choices)


def measure(plan, store, table, ids, length, logits, args):
    import ttnn

    from ..tt.wide.graph import Prompt
    from ..tt.wide.routes import allocate_records, read_records

    assert length == 32768 and args.corpus == "long"
    net = plan.backbone
    mesh = net.mesh
    cache = [store[v // GROUPS] for v in range(len(VISITS))]
    root = Path(os.environ["INKLING_LOCAL"]).parent / "reference/artifacts"
    variant = schedule(args.variant, 16) if args.scheduled else args.variant

    def trial(corpus):
        tokens, positions, mask, ref, hidden, expected = fixture(root, corpus)
        start = length if corpus == "long" else 0
        if start:
            assert torch.equal(tokens.int(), ids)
        n = len(tokens) - start
        width = len(hidden[0])
        prompt = Prompt(net, cache, width, args.context, dynamic=True, hybrid=True, variant=variant)
        prompt.update(tokens[start:].int(), start, table(start, len(tokens)))
        records = allocate_records(mesh, width)
        host = [
            ttnn.from_torch(
                x, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)
            )
            for x in hidden
        ]
        original = None
        for cutoff in (0, 1, 2, 3, 4, 5, 6, 12, 18, 24, 30, 36, 42, 48, 0):

            def replace(visit, residual, out):
                if visit < cutoff:
                    ttnn.copy_host_to_device_tensor(host[visit], out)
                if cutoff == 48:
                    # Prove that each replacement survived address reuse
                    # before the next call can consume this tensor.
                    for rank in ttnn.get_device_tensors(out):
                        torch.testing.assert_close(ttnn.to_torch(rank), hidden[visit], rtol=0, atol=0)

            prompt.run(project_last=False, exact=True, observe=replace, records=records)
            parts = [logits[:1]] if start else []
            for i in range(0, n, 32):
                end = min(n, i + 32)
                scores = net.tail.project(prompt.final, end - i, last_indices=list(range(i, end)))
                parts.append(net.tail.to_host(scores).clone())
            actual = torch.cat(parts)
            routes = read_records(records, n).long().sort(dim=2).values
            if original is None:
                if start:
                    torch.testing.assert_close(actual, logits, rtol=0, atol=0)
                original = actual, routes
            elif cutoff == 0:
                torch.testing.assert_close(actual, original[0], rtol=0, atol=0)
                torch.testing.assert_close(routes, original[1], rtol=0, atol=0)
                print("restored", corpus, flush=True)
            changed = (routes != expected).any(dim=-1)
            direct = changed[: cutoff + 1].sum(dim=1).tolist()
            score = compare(ref, actual, positions, mask)
            print(
                "replacement",
                corpus,
                cutoff,
                "changed_remaining",
                int(changed[cutoff:].sum()),
                "direct",
                direct,
                "score",
                score,
                flush=True,
            )
        prompt.close()

    # Long first. The fresh short request may reuse any physical page.
    trial("long")
    trial("short")


if __name__ == "__main__":
    from ..tt.wide.sweep import main

    main(measure)
