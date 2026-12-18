# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Replay real hash indices to count payload bytes. Excludes transport headers and retries."""
import json
import os
from collections import Counter
from pathlib import Path

import torch
from ttnn.bringup.combine_rf.sparse_combine_l1 import route


def matrix(cache: Path, case: str) -> torch.Tensor:
    # [requester, owner, layer × slot parity]. Owners cover at most two slots.
    out = torch.zeros(32, 32, 4, dtype=torch.long)
    for li, (layer, rows) in enumerate(((1, 384006168), (14, 384016682))):
        ids = torch.load(cache / f"{case}{layer}.pt", weights_only=True, mmap=True)["indices"]
        chip = ids // ((rows + 31) // 32)
        req = torch.arange(len(ids))[:, None] // 160
        group = 2 * li + torch.arange(24) % 2
        out += torch.bincount(((req * 32 + chip) * 4 + group).flatten(), minlength=4096).view(32, 32, 4)
    assert out.max() <= 160
    return out


def links(payload: torch.Tensor) -> dict:
    traffic = Counter()
    outgoing = Counter()
    for s in range(32):
        counts = Counter()
        for d in range(32):
            if s == d:
                continue
            path = route(divmod(s, 4), divmod(d, 4), 8, 4, True, True, 0)
            direction = path[0][1]
            plane = counts[direction] % 2
            counts[direction] += 1
            size = int(payload[s, d])
            outgoing[s, direction, plane] += size
            for coord, hop in path:
                traffic[coord, hop, plane] += size
    return dict(
        mean_remote_B_per_chip=sum(outgoing.values()) / 32,
        peak_inject_B=max(outgoing.values()),
        mean_hop_B_per_chip=sum(traffic.values()) / 32,
        peak_directed_link_B=max(traffic.values()),
    )


def pipeline(x: torch.Tensor) -> dict:
    """Fixed lists, two completion packets and unchanged row payload per source."""
    count = x.sum(2)
    return {
        "requests": links(torch.full_like(count, 4 * 704)),
        "responses": links((320 * count + 128).T),
        "control": links((320 * count + 64).T),
    }


def replay(x: torch.Tensor, rpp: int = 13) -> dict:
    counts = x.sum(2)

    def padded(n):
        return ((n + 63) // 64) * 64

    meta = padded(4 * (1 + counts))
    requests = padded(4 * (1 + x)).sum(2)
    windows = counts * 320
    ids = torch.tensor([[2560 if i % 4 == j % 4 and i != j else 0 for j in range(32)] for i in range(32)])

    def exchange(payload, packets):
        return dict(
            **links(payload), mean_local_and_remote_B=payload.sum().item() / 32, mean_packets=packets.sum().item() / 32
        )

    return dict(
        mean_reads=counts.sum().item() / 32,
        max_reads=int(counts.sum(0).max()),
        min_reads=int(counts.sum(0).min()),
        ids=links(ids),
        baseline_return=exchange((windows + meta).T, ((counts + rpp - 1) // rpp + 1)),
        direct_request=exchange(requests, torch.full_like(counts, 4)),
        direct_return=exchange((windows + 64).T, ((x + rpp - 1) // rpp).sum(2) + 1),
    )


if __name__ == "__main__":
    print(
        json.dumps(
            {name: replay(matrix(Path(os.environ["C"]), name)) for name in ("first", "resume", "continue", "repeat")},
            indent=2,
        )
    )
