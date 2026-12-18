# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Upper bounds on eliminating duplicate lookups, plus sender skew for real prompts."""
import json
import os
from collections import Counter
from pathlib import Path

import torch

from .traffic import matrix, replay, route


def routing(payload: torch.Tensor, policy: str) -> dict:
    """Hypothetical paths. Different paths require corresponding fabric routing support."""
    inject, links = Counter(), Counter()
    for src in range(32):
        count = Counter()
        for dst in range(32):
            if src == dst:
                continue
            a, b = divmod(src, 4), divmod(dst, 4)
            path = route(a, b, 8, 4, True, True, 0, ytie=policy != "default")
            if policy == "split" and (src // 4 + dst // 4) % 2 and a[1] != b[1]:
                pivot = a[0], b[1]
                path = route(a, pivot, 8, 4, True, True, 0) + route(pivot, b, 8, 4, True, True, 0)
            direction = path[0][1]
            link = count[direction] % 2
            count[direction] += 1
            inject[src, direction, link] += int(payload[src, dst])
            for coord, hop in path:
                links[coord, hop, link] += int(payload[src, dst])
    return dict(active_senders=len(inject), max_sender_B=max(inject.values()), max_link_B=max(links.values()))


def potential(cache: Path, case: str) -> dict:
    x = matrix(cache, case)
    reads = int(x.sum())
    assert reads == 32 * 160 * 24 * 2
    unique = {}
    for width in (32, 160, 5120):
        total = 0
        for layer in (1, 14):
            ids = torch.load(cache / f"{case}{layer}.pt", weights_only=True, mmap=True)["indices"]
            # Row numbers are absolute within one layer. Keep different groups disjoint.
            group = torch.arange(len(ids), dtype=torch.long)[:, None] // width
            total += (ids.long() + group * (1 << 32)).unique().numel()
        unique[width] = total
    assert unique[5120] <= unique[160] <= unique[32] <= reads
    ret = replay(x)["direct_return"]
    paths = {policy: routing((x.sum(2) * 320 + 64).T, policy) for policy in ("default", "tie", "split")}
    assert paths["default"]["max_link_B"] == ret["peak_directed_link_B"]
    assert paths["default"]["max_sender_B"] == ret["peak_inject_B"]
    # Four lengths and flattened local row numbers, padded to 64 bytes.
    combined = ((x.sum(2) * 4 + 16 + 63) // 64) * 64
    return dict(
        rows=reads,
        unique_by_group_tokens=unique,
        routes=paths,
        mean_active_sender_B=ret["mean_remote_B_per_chip"] * 32 / paths["default"]["active_senders"],
        mean_empty_request_groups=int((x == 0).sum()) / 32,
        max_combined_request_B=int(combined.max()),
        combined_request_B_per_chip=float(combined.sum()) / 32,
    )


if __name__ == "__main__":
    print(json.dumps({case: potential(Path(os.environ["C"]), case) for case in ("first", "resume")}, indent=2))
