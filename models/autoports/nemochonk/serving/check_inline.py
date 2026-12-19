# SPDX-License-Identifier: Apache-2.0
"""Compare inline GDP checkpoints, aligned stops and actual prefix hits for every partial page."""

import time

import torch


def cases(sizes):
    # Exercise all five trace shapes with fresh and continued state.
    # Offsets also distinguish cache keys that have the same length.
    for suffix in range(1, 32):
        size = sizes[(suffix - 1) % len(sizes)]
        lead = 128 if suffix % 2 == 0 else 0
        yield size, lead, suffix


def check(model, tokens, chunk, clip):
    import ttnn

    from ..tt.cache_size import same_trace
    from .session import Tokens, admit

    gen = model.generator
    sizes = gen.model.prompt.sizes
    assert gen.model.inline_prefix and gen.capacity == 16 and sizes == (128, 512, 1024, 2048, 4096)
    assert gen.prefix is not None and chunk == sizes[-1]
    table = (torch.randperm(gen.pages - 1, generator=torch.Generator().manual_seed(921), dtype=torch.int32) + 1)[None]
    for size, lead, suffix in cases(sizes):
        boundary = lead + size - 32
        n = boundary + suffix
        ids = tokens[suffix * 11 : suffix * 11 + n]
        assert len(ids) == n and same_trace(lead, n, boundary, sizes)
        if lead:
            admit(model, ids[:lead], table, 0, chunk, False)
        gen.runtime.sync()
        before = time.monotonic()
        saved = gen.prefix.saved
        cold = admit(model, ids, table, lead, chunk, True).clone()
        ms = 1000 * (time.monotonic() - before)
        assert gen.prefix.saved == saved + 1
        model.release_request(0)
        owner = Tokens(ids)
        assert clip(owner, boundary) == boundary
        reused = gen.prefix.reused
        warm = admit(model, ids, table, boundary, chunk, True)
        assert gen.prefix.reused - reused == boundary
        if not torch.equal(warm.view(torch.int32), cold.view(torch.int32)) or not cold.isfinite().all():
            raise AssertionError(
                (size, lead, suffix, "restored logits", int((warm != cold).sum()), float((warm - cold).abs().max()))
            )
        model.release_request(0)
        # The short suffix above and this aligned stop cannot overwrite
        # the checkpoint lane. Rebuild from token zero, no prefix hit.
        if lead:
            admit(model, ids[:lead], table, 0, chunk, False)
        gen.runtime.sync()
        before = time.monotonic()
        admit(model, ids[:boundary], table, lead, chunk, False)
        live = gen.lanes[0]
        gen.runtime.sync()
        aligned = 1000 * (time.monotonic() - before)
        layers = 0
        for index, parts in model.cache.items():
            if len(parts) != 2:
                continue
            layers += 1
            for key, tensor in zip(("history", "state"), parts, strict=True):
                shards = ttnn.get_device_tensors(tensor)
                assert len(shards) == 4
                for rank, shard in enumerate(shards):
                    data = ttnn.to_torch(shard).reshape(gen.capacity + 1, -1)
                    expected, snapshot = data[live], data[-1]
                    if (
                        not torch.equal(expected.view(torch.uint8), snapshot.view(torch.uint8))
                        or not expected.isfinite().all()
                    ):
                        raise AssertionError((size, lead, suffix, index, rank, key, int((expected != snapshot).sum())))
        assert layers == 32
        other = admit(model, ids, table, boundary, chunk, True)
        if not torch.equal(other.view(torch.int32), cold.view(torch.int32)):
            raise AssertionError((size, lead, suffix, "split logits"))
        model.release_request(0)
        print("inline", size, lead, suffix, "full_ms", round(ms, 3), "aligned_ms", round(aligned, 3), flush=True)
