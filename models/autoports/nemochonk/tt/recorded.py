# SPDX-License-Identifier: Apache-2.0
"""Host validation of native BF16 sparse-attention replay windows."""

import torch


def valid_cache(raw, table, end):
    if raw.ndim != 2 or raw.shape[0] % 32 or raw.shape[1] not in (128, 512) or raw.dtype != torch.bfloat16:
        raise ValueError("Expected complete BF16 pages")
    if end % 32 or not 0 < end <= raw.shape[0] or table.ndim != 2 or table.shape[0] != 1 or table.shape[1] < end // 32:
        raise ValueError("Invalid capture window or page table")
    pages = table[0, : end // 32].long()
    if pages.unique().numel() != len(pages) or pages.min() < 1 or pages.max() >= raw.shape[0] // 32:
        raise ValueError("Invalid physical page IDs")
    selected = raw.view(-1, 32, raw.shape[1]).index_select(0, pages).flatten(0, 1)
    if not selected.isfinite().all():
        raise ValueError("Nonfinite cache data")
    return selected


def verify_native(kv, keys, projected, prefix):
    end = prefix + 512
    for x, shape in ((kv, (end, 512)), (keys, (end, 128)), (projected, (4, 512, 2304))):
        if x.dtype != torch.bfloat16 or x.shape != shape or not x.isfinite().all():
            raise ValueError("Malformed BF16 replay")
    for rank in projected:
        for start, source in [(1024, kv), (2112, keys)]:
            actual = rank[:, start : start + source.shape[1]]
            if not torch.equal(actual.view(torch.int16), source[prefix:].view(torch.int16)):
                raise ValueError(f"Projection and cache disagree at offset {start}")
