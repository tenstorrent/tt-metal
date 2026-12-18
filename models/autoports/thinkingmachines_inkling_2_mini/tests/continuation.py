# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Record visible KV and per-layer drift at a real long-context fork."""

import os
from pathlib import Path

import torch

import ttnn

from ..tt.decoder.variants import paired_visits
from ..tt.hybrid_layout import BLOCK, GROUPS, WINDOW
from ..tt.wide.sweep import main
from .fidelity import snapshot


def record(plan, store, table, ids, length, logits, args):
    dest = Path(os.environ["INKLING_LOCAL"]) / "scores" / (Path.cwd().name + "-continuation")
    dest.mkdir(exist_ok=False)
    assert length % BLOCK == 0 and len(ids) - length < WINDOW
    # The prefix leases have not wrapped. Read before the instrumented
    # replay and retain only pages actually visible to the first query.
    pages = table(length, length + 1)[:, : length // BLOCK]
    for buffer, physical in enumerate(store):
        shards = ttnn.get_device_tensors(physical[1])
        paired = buffer * GROUPS < paired_visits(args.variant)
        by_rank = [ttnn.to_torch(s).reshape(-1, 8 if paired else 4, BLOCK, 128) for s in shards]
        for group in range(GROUPS):
            visit = buffer * GROUPS + group
            indices = pages[group] if group == GROUPS - 1 else pages[group, -WINDOW // BLOCK :]
            assert indices.min() > 0
            x = torch.stack([a.index_select(0, indices) for a in by_rank], dim=1)
            if paired:
                x = x[:, :, :4].float() + x[:, :, 4:].float()
            # [page,rank,kind,head,token,channel] to [kind,position,head,channel]
            x = x.reshape(len(indices), 4, 2, 2, BLOCK, 128).permute(2, 0, 4, 1, 3, 5).reshape(2, -1, 8, 128)
            torch.save(x, dest / f"kv_{visit:02d}.pt")
        print("recorded cache", buffer, flush=True)
    samples = []
    for begin in range(length, len(ids), plan.rows):
        end = min(begin + plan.rows, len(ids))
        plan.update(ids[begin:end], torch.arange(begin, end), table(begin, end)[None])
        plan.execute()
        out = plan.backbone.tail.to_host(plan.logits)[: end - begin]
        torch.testing.assert_close(out, logits[1 + begin - length : 1 + end - length], rtol=0, atol=0)
        samples.append(snapshot(plan, end - begin))
    torch.save(dict(samples=samples, variant=args.variant, length=length, logits=logits), dest / "trace.pt")
    print("continuation logits exact at every row", dest, flush=True)


if __name__ == "__main__":
    main(record)
