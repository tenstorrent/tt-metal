# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tests/host/decode_blocks.cpp: the decode program's code for the placement of KV blocks, compiled for the host; and its buffers in L1."""
import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


@pytest.mark.parametrize("rows, joint", ((32, 0), (16, 0), (16, 4), (16, 8), (16, 16), (8, 8)))  # joint: rows of a group that share blocks (decode.py)
def test_every_block_has_one_core(tmp_path, rows, joint):
    exe = tmp_path / "decode_blocks"
    src = Path(__file__).parent / "host/decode_blocks.cpp"
    subprocess.run(["g++", "-std=c++20", "-O2", f"-DROWS={rows}", f"-DJOINT={joint}", "-o", exe, src], check=True)
    out = subprocess.run([exe], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stdout


@pytest.mark.parametrize("rows, joint", ((32, 0), (16, 0), (16, 8), (8, 0), (8, 8)))
def test_buffers_where_the_kernels_expect_them(monkeypatch, rows, joint):
    """The program's buffers placed as tt-metal does it, each at the highest end of the earlier ones on its own cores: no number twice on a
    core, the end within the L1 that the drafter leaves, and every buffer that others write to where decode.py tells the kernels."""
    ttnn = mock.MagicMock()
    ttnn.CBFormatDescriptor = ttnn.CBDescriptor = lambda **k: SimpleNamespace(**k)
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    name = "models.autoports.meta_models_muse_glimmer_1_5_30b.tt.decode"
    spec = importlib.util.find_spec(name)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    D.crs = list
    p, d = D.place(), object.__new__(D.Decode)
    d.st, d.strips = [p["streams"][s] for s in range(D.L.STREAMS)], p["strips"]
    d.strip_cores = [(x, y) for (x0, y0), (x1, y1) in d.strips for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    d.sd = [c for c in p["free"] if c not in D.HUBS + D.PREP][: D.SDPA]
    d.helpers = [[c for c in d.sd if (c in d.strip_cores) == s][: D.L.STREAMS] for s in (True, False)]
    d.cores = [(x, y) for x in range(D.GRID[0]) for y in range(D.GRID[1])]
    d.rows = d.valid = rows
    d.groups, d.joint, d.halves, d.dtypes, d.help, d.embed, d.head = True, joint, 3, ("bfp8",) * 3, D.PARTS, 1, 1
    d.kv_ring, d.maxb, d.ring_kb, d.taps, d.x, d.x_from, d.pt_w, d.sums = 5, 3, None, None, True, None, 128, None
    d.tile = d.tile16 = d.tile8 = d.mesh = d.tokens = None
    d.room = 1236352
    cbs, off = d._cbs()
    end, at = {}, {}
    for cb in cbs:
        if not isinstance(getattr(cb, "core_ranges", None), list):
            continue  # over a tensor
        start = max(end.get(c, 0) for c in cb.core_ranges)
        for c in cb.core_ranges:
            end[c] = start + cb.total_size
            for f in cb.format_descriptors:
                assert cb.total_size % f.page_size == 0, f.buffer_index
                assert f.buffer_index not in at.setdefault(c, {}), (c, f.buffer_index)
                at[c][f.buffer_index] = start
    assert max(end.values()) <= d.room
    # INV, Q and ACT_O on all cores that have them; ACT_H on the strips, its slices from WIDE on elsewhere too; the prep cores' and the leaders'
    for i, cores in ((1, d.cores), (24, d.cores), (2, [c for c in d.strip_cores if c in d.st + d.sd]), (3, d.st), (22, d.st), (30, D.PREP), (39, D.PREP), (44, D.PREP), (54, d.sd), (50, d.sd)):
        assert {at[c][i] for c in cores} == {off[i]}, i
    if rows <= 16:
        assert {at[c][2] for c in d.cores if c not in d.strip_cores} == {off[2] + D.WIDE * 8 * rows * 64}
