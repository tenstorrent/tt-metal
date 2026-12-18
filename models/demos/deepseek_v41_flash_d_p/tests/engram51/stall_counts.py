# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Count packets by requester, owner, layer, slot parity and wave from the CPU oracle."""
import json
import os
from pathlib import Path

import torch


def packet_counts(cache: Path) -> dict:
    groups = torch.zeros(32, 32, 4, 2, dtype=torch.long)
    token = torch.arange(5120)[:, None]
    for i, (layer, rows) in enumerate(((1, 384006168), (14, 384016682))):
        ids = torch.load(cache / f"first{layer}.pt", weights_only=True, mmap=True)["indices"]
        owner = ids // ((rows + 31) // 32)
        group = 2 * i + torch.arange(24) % 2
        wave = token % 160 >= 96
        idx = ((token // 160 * 32 + owner) * 4 + group) * 2 + wave
        groups += torch.bincount(idx.flatten(), minlength=groups.numel()).reshape(groups.shape)
    assert groups.sum() == 5120 * 48
    remote = groups[~torch.eye(32, dtype=torch.bool)]
    # Each original 13-row page is segmented separately, including the partial last page.
    packets = {
        cap: int(((remote // 13) * ((13 + cap - 1) // cap) + (remote % 13 + cap - 1) // cap).sum())
        for cap in (13, 7, 4)
    }
    return dict(
        remote_bytes=int(remote.sum()) * 320,
        remote_packets=packets,
        tiny_bytes=packets[13] * 64,
        merged_packets=int((remote > 0).sum()),
        read_bytes=int(groups.sum()) * 320,
        bulk_requests=int(((groups + 12) // 13).sum()),
    )


if __name__ == "__main__":
    print(json.dumps(packet_counts(Path(os.environ["C"])), indent=2))
