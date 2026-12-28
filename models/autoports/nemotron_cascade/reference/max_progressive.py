# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Probe the effect of changing earlier cache entries before the rest of prefill."""

import argparse
from pathlib import Path

import torch

from .compare import compare, replay
from .gpqa_stream import session
from .max_context import ATTENTION, Inputs
from .max_device_history import NAMES, copy, encode
from .max_later import ROWS, TOTAL, emit
from .max_reconstruct import load
from .max_windows import STARTS


def substitute(d, model, pos):
    """Rebuild the logical history in physical pages 1..pos/128 inclusive."""
    import ttnn

    ttnn.synchronize_device(model.mesh)
    pages = pos // 128
    assert 0 < pos < TOTAL and pos % ROWS == 0
    for i in d.a.layers:
        kv = d.teacher_kv(i)
        cache = model.layers[i]["aux"]
        assert len(cache) == 4
        for j, (name, target) in enumerate(zip(NAMES, cache, strict=True)):
            data = torch.zeros((2, *target.shape), dtype=torch.bfloat16)
            data[:, 1 : 1 + pages].copy_(encode(kv[j % 2][:pos], name))
            copy(model.mesh, target, data.repeat_interleave(2, dim=0), tile=True)
            del data
        del kv
        emit("teacher_kv", pos=pos, layer=i)


def advance(d, adapter, cache, start, stop, applied):
    # End the request at a whole bulk block before projecting the last token.
    # The following request can restore this state at the exact T1024 boundary.
    prefix = adapter.generator.prefix
    ids = d.gold["tokens"].int().reshape(1, -1)
    table = torch.arange(1, 1 + TOTAL // 128, dtype=torch.int32).reshape(1, -1)
    hits = prefix.hits
    assert 0 <= start < stop < TOTAL and start % ROWS == stop % ROWS == 0
    for pos in range(start, stop, ROWS):
        end = pos + ROWS
        adapter.prefill_forward(
            ids[:, :end],
            [pos],
            [end],
            table,
            cache,
            empty_slots=[0],
            original_prompt_lens=[stop + 1],
            prefill_sampling_mask=[False],
        )
        if end in d.a.fix_at:
            assert end not in applied
            substitute(d, adapter.generator.model, end)
            applied.add(end)
        if end % 32768 == 0:
            emit("progress", end=end, stop=stop)
    assert prefix.hits == hits + int(start > 0)
    assert prefix.clip(ids[0], stop) == stop
    adapter.release_request(0)


def run(a):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    d = Inputs(a)
    assert len(set(a.layers)) == len(a.layers)
    assert len(set(a.fix_at)) == len(a.fix_at)
    assert all(0 < n < TOTAL - ROWS and n % ROWS == 0 for n in a.fix_at)
    with session() as (adapter, cache):
        prefix = adapter.generator.prefix
        start = 0
        applied = set()
        for prompt in STARTS:
            last = prompt == STARTS[-1]
            root = a.maximum if last else a.saved
            stem = "max" if last else f"p{prompt}"
            ref = d.gold if last else load(a.windows / f"{stem}.pt")
            assert torch.equal(ref["tokens"], d.gold["tokens"][: len(ref["tokens"])])
            assert ref["positions"][0] == prompt - 1
            anchor = (prompt - 1) // ROWS * ROWS
            advance(d, adapter, cache, start, anchor, applied)
            hits = prefix.hits
            logits = replay(adapter, cache, ref, ROWS, restore=anchor)
            assert prefix.hits == hits + 1
            cold = load(root / f"{stem}-cold.pt")
            if not applied:
                torch.testing.assert_close(logits, cold, atol=0, rtol=0)
            report = compare(logits, ref, aggregate=True)
            emit(
                "window",
                prompt=prompt,
                anchor=anchor,
                applied=sorted(applied),
                identical=int((logits == cold).sum()),
                **report,
            )
            # The next branch restores BEFORE all tail computation and
            # overwrites the discarded tail KV using full prompt arithmetic.
            start = anchor
        assert applied == set(a.fix_at)
        emit("complete", **prefix.stats())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "directory", "later", "windows", "saved", "maximum"):
        p.add_argument(name, type=Path)
    p.add_argument("--fix-at", type=int, nargs="+", default=())
    p.add_argument("--layers", type=int, nargs="+", default=ATTENTION, choices=ATTENTION)
    run(p.parse_args())
