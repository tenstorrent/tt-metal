# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Test two bulk expert precision budgets without changing the production loader or decode weights."""

import argparse
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch

from . import max_paths
from .compare import compare, replay
from .gpqa_stream import session
from .max_context import Inputs
from .max_later import ROWS, emit
from .max_progressive import advance
from .max_reconstruct import load
from .max_windows import STARTS


def score(a):
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    d = Inputs(a)
    a.fix_at = ()
    with session() as (adapter, cache):
        start = 0
        prefix = adapter.generator.prefix
        # Reference inputs are only read to score the outputs. The first
        # call uses actual token IDs and retains the complete device history.
        for prompt in STARTS:
            ref = d.gold if prompt == STARTS[-1] else load(a.windows / f"p{prompt}.pt")
            assert torch.equal(ref["tokens"], d.gold["tokens"][: len(ref["tokens"])])
            anchor = (prompt - 1) // ROWS * ROWS
            before = time.monotonic()
            advance(d, adapter, cache, start, anchor, set())
            hits = prefix.hits
            first = replay(adapter, cache, ref, ROWS, restore=anchor)
            end = time.monotonic()
            split = prefix.clip(ref["tokens"], prompt - 1)
            assert split == prompt - 128 and split > anchor
            # Resume the already populated attention pages and the last
            # available aligned recurrent snapshot as a separate request.
            second = replay(adapter, cache, ref, ROWS, restore=split)
            assert prefix.hits == hits + 2
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            emit(
                "pair_window",
                prompt=prompt,
                variant=a.variant,
                logits=first.numel(),
                elapsed_s=end - before,
                **compare(first, ref, aggregate=True),
            )
            start = anchor
        emit("complete", **prefix.stats())


def run(a):
    import ttnn

    from ..tt import moe
    from ..tt.layer import upload
    from ..tt.projection_planes import expert_pair

    original = moe.prompt_weights
    used = {}

    def prepare(mesh, snapshot, index, state):
        # Use the checked pair constructor but allocate only the requested
        # prompt operands. Decoding continues to read the original BF16 matrices.
        if index in (8, 10):
            planes = []
            both = index == (8 if a.variant == "add10" else 10)
            for down in (False, True) if both else (False,):
                for x in expert_pair(state, down=down, clip=True):
                    planes.append(upload(mesh, x, True))
                    ttnn.synchronize_device(mesh)
        else:
            planes = original(mesh, snapshot, index, state)
        assert all(t.dtype == ttnn.bfloat16 for t in planes)
        used[index] = len(planes)
        emit("planes", layer=index, count=len(planes))
        return tuple(planes)

    with patch.dict(os.environ, CASCADE_EXPERT_PLANES="1,3,6,8,10", CASCADE_DRAM_BYTES="1"):
        with patch.object(moe, "prompt_weights", prepare):
            if a.probe:
                a.cuts = (5,)
                max_paths.main(a)
            else:
                score(a)
    assert set(used) == {1, 3, 6, 8, 10} and sum(used.values()) == 18


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("weights", "directory", "later", "captures", "windows"):
        p.add_argument(key, type=Path)
    p.add_argument("variant", choices=("add10", "shift8"))
    p.add_argument("--probe", action="store_true")
    run(p.parse_args())
