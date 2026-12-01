# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only test of (다-2) model.page_jobs: the numpy job table of ResidentModel._page_copy equals the former per-job
loop's table word for word (the same device work: restores, snapshots, swaps stay bit-identical), for tables of a few
jobs to a long KV restore's, with and without a page-bytes field, and keeps the tensors' first-use order."""
import numpy as np
import pytest
import torch

from qwen36_resident.model import page_jobs


class T:
    def __init__(self, addr):
        self.addr = addr

    def buffer_address(self):
        return self.addr


def reference(copies, n, K, banks):
    """the per-job loop of _page_copy before 다-2"""
    most = -(-max(1, -(-len(copies) // K)) // banks) * banks
    jobs = torch.zeros(n, K * most, 16, dtype=torch.int64)
    for j, (src, sp, dst, dp, cnt, *pb) in enumerate(copies):
        row = (j % K) * most + j // K
        jobs[:, row, 1], jobs[:, row, 2], jobs[:, row, 3] = src.buffer_address(), sp, pb[0] if pb else 4096
        jobs[:, row, 5], jobs[:, row, 6], jobs[:, row, 7] = dst.buffer_address(), dp, cnt
    jobs[:, :, 0] = torch.arange(n)[:, None]
    table = (jobs & 0xFFFFFFFF).numpy().astype(np.uint32).view(np.int32)
    return table, most, list({id(t): t for c in copies for t in (c[0], c[2])}.values())


@pytest.mark.parametrize("nj", [0, 1, 7, 64, 1000, 6144])
def test_page_jobs_equals_the_loop(nj):
    g = torch.Generator().manual_seed(nj)
    ts = [T(int(a)) for a in (0x10_0000, 0xFFFF_F000, 0x1_2345_6000, 0x40_0000)]  # (one past 32 bits: masked alike)
    copies = []
    for j in range(nj):
        a, b = torch.randint(0, len(ts), (2,), generator=g).tolist()
        sp, dp, cnt = torch.randint(0, 1 << 20, (3,), generator=g).tolist()
        c = (ts[a], sp, ts[b], dp, cnt % 17 + 1)
        copies.append(c + ((4608,) if j % 3 else ()))
    for n, K, banks in ((4, 8, 8), (4, 8, 7), (1, 3, 8)):
        got, ref = page_jobs(copies, n, K, banks), reference(copies, n, K, banks)
        assert got[1] == ref[1]
        assert got[0].shape == ref[0].shape and np.array_equal(got[0], ref[0])
        assert [id(t) for t in got[2]] == [id(t) for t in ref[2]]
