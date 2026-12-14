# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""D-in's host models (fused/dfly2/d_in.py; spec hy4_specs/dfly2_device_spec.md 3.4 row D-in, WP6), host only: nothing
opens a device (run it, as every test of this work, with TT_METAL_MOCK_CLUSTER_DESC_PATH set and HY4_MOCK=1).

  test_restore_rule            the kept row of src[r] on a live first row of a block with a source (start == position,
        src < 8), zeros on every other row: DRAFT rows, a first row without a source (NONE), a source word past the
        table, idle rows, a host-written row whose start is another row's position
  test_restore_bytes           kernels/restore_kept.cpp's byte moves, transcribed (d_in.restore_bytes), on the kept
        rows' TILE bytes of the site's rows-page layout (ihc_site layout.rows_to_pages) of K cores x PY pages: the F shards
        it leaves are host_restore's rows in the same layout, bit for bit (K = 48 / PY 1 and K = 24 / PY 2)
  test_host_x_from_the_walk    x = T'[table id] + F on a host-written pass with DRAFT rows behind a layout change and
        on the device pass that follows it (walk.py dfly_in_walk on the pages dfly_host_page / the walk make): first
        rows take the kept row of the src the host wrote, then of first + accepted; DRAFT rows are T'[mask] = E[mask]
  test_attach_in_reads_this_drafters_table   Drafter.attach_in without a table reads T' from the drafter's own ``out``
        under the stamp this run reads (Drafter._want(), as its dense streams), not $HY4_DFLY2_WEIGHTS under that
        directory's own stamp; no ``out`` at all is refused

Lines start with HY4_DF6.
"""

import random
from types import SimpleNamespace

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import d_in as DI
from models.experimental.hy4_preview.fused.ihc_site import layout
from models.experimental.hy4_preview.fused.model import walk as W

C = 6144
ROWS = 8


def tiles_of(m: torch.Tensor) -> torch.Tensor:
    """[32, N] -> the TILE layout's element order, tile after tile (faces 0 .. 3 of 16 x 16, row-major)."""
    n = m.shape[1] // 32
    return m.reshape(2, 16, n, 2, 16).permute(2, 0, 3, 1, 4).reshape(-1)


def untile(v: torch.Tensor, n: int) -> torch.Tensor:
    return v.reshape(n, 2, 2, 16, 16).permute(1, 3, 0, 2, 4).reshape(32, n * 32)


def bf16_bytes(v: torch.Tensor) -> bytes:
    return v.to(torch.bfloat16).contiguous().view(torch.int16).numpy().tobytes()


def from_bf16_bytes(b: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(b), dtype=torch.int16).view(torch.bfloat16).float()


def test_restore_rule():
    kept = torch.arange(ROWS, dtype=torch.float32)[:, None].expand(ROWS, 4).clone() + 1
    IDLE = W.IDLE
    # rows: 0 first row src 5 | 1, 2 DRAFT rows | 3 first row src NONE | 4 first row src 8 | 5 idle (src 2) |
    # 6 a row whose start is not its position (src 1) | 7 first row src 0
    positions = [100, 101, 102, 40, 50, IDLE, 71, 9]
    block = [5, 5, 5, W.NONE, 8, 2, 1, 0] + [100, 100, 100, 40, 50, IDLE, 70, 9]
    f = DI.host_restore(kept, block, positions)
    want = [6, 0, 0, 0, 0, 0, 0, 1]
    assert [float(v) for v in f[:, 0]] == want, f[:, 0]
    assert DI.takes(block, positions) == [5, None, None, None, None, None, None, 0]


def test_restore_bytes():
    g = torch.Generator().manual_seed(3)
    kept = (torch.randn(ROWS, C, generator=g) * 2).to(torch.bfloat16).float()
    rng = random.Random(4)  # bearer:disable python_lang_weak_random
    for K in (48, 24):
        py = C // 32 // K // 4
        n = C // 4 // 32
        assert K * py == n
        pages = bf16_bytes(tiles_of(layout.rows_to_pages(kept)))
        for _ in range(40):
            positions = [rng.choice([rng.randrange(1000), W.IDLE]) for _ in range(ROWS)]
            starts = [p if rng.random() < 0.6 else rng.randrange(1000) for p in positions]
            srcs = [rng.choice([rng.randrange(ROWS), W.NONE, 8, 9]) for _ in range(ROWS)]
            block = srcs + starts
            got = DI.restore_bytes(pages, block, positions, py, K)
            got_rows = layout.pages_to_rows(untile(from_bf16_bytes(got), n))
            want = DI.host_restore(kept, block, positions)
            assert torch.equal(got_rows, want), (K, block, positions)
    print(f"HY4_DF6 restore: the kernel's byte moves == host_restore on the rows-page layout (K 48 / 24)")


def test_host_x_from_the_walk():
    g = torch.Generator().manual_seed(5)
    vocab = 4096
    table = torch.randn(vocab, 16, generator=g).to(torch.bfloat16).float()
    kept = torch.randn(ROWS, 16, generator=g).to(torch.bfloat16).float()
    mask = 4000
    # a host-written pass with DRAFT rows behind a layout change: one conversation on rows 2 .. 6 (width 5), its
    # source row 6 of the pass before (another layout), its bonus 77 at 300
    wiring = [0] * ROWS
    for k in range(5):
        wiring[2 + k] = W.wiring_word(2, k, 5)
    tokens = [None, None, 77, None, None, None, None, None]
    positions = [None, None, 300, 301, 302, 303, 304, None]
    kinds = [W.KIND_IDLE] * 2 + [W.KIND_TOKEN] + [W.KIND_DRAFT] * 4 + [W.KIND_IDLE]
    src = [None, None, 6, 6, 6, 6, 6, None]
    page, forced, source, _ = W.dfly_host_page(tokens, positions, kinds, src, wiring, [10_000] * ROWS)
    bcast, fed3, src16, clear = W.dfly_in_walk(page, [0] * 16, forced, source, vocab, mask)
    x = DI.host_x(table, kept, bcast)
    assert torch.equal(x[2], table[77] + kept[6])
    assert all(torch.equal(x[r], table[mask]) for r in range(3, 7))
    assert all(torch.equal(x[r], table[0]) for r in (0, 1, 7))  # (an idle row: table id 0, as IN's idle rows)
    assert W.block_page(bcast) == [W.NONE, W.NONE, 6, 6, 6, 6, 6, W.NONE] + [W.IDLE, W.IDLE] + [300] * 5 + [W.IDLE]
    assert clear and src16[:8] == bcast[16:24]
    # the device pass behind it: the verify fed the drafts (form 4); 2 of 4 accepted -> src = 2 + 2, start 303
    drafts = [0, 0, 0, 501, 502, 9, 9, 0] + [0] * 8
    fed = W.dfly_in_feed(fed3, drafts, vocab)
    page[0:16] = fed
    # (row 2 chose 501 = draft 1, row 3 chose 502 = draft 2, row 4 not 9)
    ids = [0, 0, 501, 502, 600, 0, 0, 0] + [0] * 8
    bcast2, _, _, clear2 = W.dfly_in_walk(page, ids, [0] * 16, [W.NONE] * 16, vocab, mask)
    assert bcast2[8:16] == [W.IDLE, W.IDLE, 303, 304, 305, 306, 307, W.IDLE] and not clear2
    assert bcast2[16:24] == [W.NONE, W.NONE] + [4] * 5 + [W.NONE] and bcast2[24:32][2:7] == [303] * 5
    x2 = DI.host_x(table, kept, bcast2)
    assert torch.equal(x2[2], table[600] + kept[4]) and all(torch.equal(x2[r], table[mask]) for r in range(3, 7))
    print("HY4_DF6 host x: a host-written pass takes the host's src, the device pass behind it first + accepted")


def test_attach_in_reads_this_drafters_table(monkeypatch, tmp_path):
    from models.experimental.hy4_preview.fused.dfly2 import section as SE

    calls, built = [], []
    monkeypatch.setattr(DI, "fusion_table", lambda out=None, want=None: calls.append((out, want)) or "T'")
    monkeypatch.setattr(DI, "DraftIn", lambda model, table, kept, **kw: built.append((table, kept)) or "d_in")
    # (the environment names ANOTHER conversion: a drafter revision or a re-conversion on the same embedding)
    monkeypatch.setenv("HY4_DFLY2_WEIGHTS", str(tmp_path / "B"))
    source = SimpleNamespace(cfg=SimpleNamespace(attention=SimpleNamespace(norm_eps=1e-5)))
    want = {"stamp": "the run's", "mechanical": False}
    ds = SimpleNamespace(keep=SimpleNamespace(kept="kept"))
    dr = SE.Drafter(source=source, out=str(tmp_path / "A"), want=want)
    dr.attach_in(ds)
    assert calls == [(str(tmp_path / "A"), want)], calls
    assert built == [("T'", "kept")] and dr.d_in == "d_in" and dr.on and dr.state is ds
    # (a table handed in is taken as it is: nothing is read)
    dr2 = SE.Drafter(source=source, out=str(tmp_path / "A"), want=want)
    dr2.attach_in(ds, table="mine")
    assert len(calls) == 1 and built[-1] == ("mine", "kept")
    # (no conversion named at all: refused, not a KeyError from the environment)
    monkeypatch.delenv("HY4_DFLY2_WEIGHTS")
    dr3 = SE.Drafter(source=source, want=want)
    with pytest.raises(AssertionError, match="HY4_DFLY2_WEIGHTS"):  # allow-pytest.raises: the drafter's own check
        dr3.attach_in(ds)
    print("HY4_DF6 attach_in: T' from the drafter's out under its run stamp, not the environment's directory")
