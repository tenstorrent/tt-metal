# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (no device): pone F-S10, TtWindowCache._ring_carry's direct read (wire pb6: slice / slice / concat with offsets by position and
owner chip, built at serve time after rel7's capture, P layer 0's carry and APC's tip tap on the pin) as one fixed-shape program set
(_ring_carry_fixed: ring tilized, gathered over the mesh, untilized, a zero block appended, one embedding through ring_carry_ids).

1. Equivalence: the rows ring_carry_ids picks from the gathered ring + zero block == what the old path's slices / owner runs / concat /
   leading zeros give (a torch model of both, over random rings, owners, starts and lo), bit for bit.
2. Program keys: the ops and shapes of _ring_carry_fixed do not depend on the start, lo or the owners (a recording fake).
"""

import types

import torch

from models.demos.deepseek_v41_flash_d_p.tt import attention as A

RING, WINDOW, W = A.RING, A.WINDOW, 8  # (W: a narrow row width for the model; the id math does not depend on it)


def _ring_book(own_blocks):
    r = object.__new__(A.WindowRing)
    r.reset()
    r.own = list(own_blocks)
    return r


def _old_carry(rings, ring, start, lo):
    """the old _ring_carry's direct path on host data: per chip its ring rows of [p0, start) in position order; with any owned block the
    mesh gather (chip-linear) and the owner runs (owner None: chip 0's copy); zeros before p0. -> [chips, 128, W]"""
    chips = rings.shape[0]
    n = min(WINDOW, start - max(0, lo))
    p0 = start - n
    local = (
        torch.stack([torch.stack([rings[c, p % RING] for p in range(p0, start)]) for c in range(chips)]) if n else None
    )
    owners = [ring.own[(q // 32) % ring.BLOCKS] for q in range(p0, start, 32)]
    if n and any(o is not None for o in owners):
        gat = local.reshape(chips * n, -1)
        rows = torch.cat(
            [gat[(owners[k] or 0) * n + 32 * k : (owners[k] or 0) * n + 32 * (k + 1)] for k in range(len(owners))]
        )
        out = rows.unsqueeze(0).expand(chips, -1, -1)
    else:
        out = local
    if n == WINDOW:
        return out
    z = torch.zeros(chips, WINDOW - n, rings.shape[-1])
    return z if out is None else torch.cat([z, out], 1)


def test_ring_carry_ids_equal_the_old_path():
    g = torch.Generator().manual_seed(0)
    chips = 32
    for trial in range(400):
        own = []
        rings = torch.randn(chips, RING, W, generator=g)
        for j in range(RING // 32):  # (a block is owned by one chip, or None = every chip wrote the same rows)
            if int(torch.randint(0, 3, (1,), generator=g)) == 0:
                own.append(None)
                rings[:, 32 * j : 32 * (j + 1)] = rings[0, 32 * j : 32 * (j + 1)]
            else:
                own.append(int(torch.randint(0, chips, (1,), generator=g)))
        ring = _ring_book(own)
        start = 32 * int(
            torch.randint(1, 125, (1,), generator=g)
        )  # (chunk starts and lo are 32-aligned: the old path's runs assume it)
        lo = 32 * int(torch.randint(-2, start // 32, (1,), generator=g)) if trial % 3 == 0 else 0
        if start - max(0, lo) <= 0:
            continue
        ids = A.ring_carry_ids(ring, start, lo, chips)
        table = torch.cat([rings.reshape(chips * RING, W), torch.zeros(32, W)])
        new = table[ids]
        old = _old_carry(rings, ring, start, lo)
        for c in range(
            chips
        ):  # (the new read gives every chip the same rows; the old one too, up to the replicated None blocks)
            assert torch.equal(new, old[c]), (trial, start, lo, own, c)


def test_ring_carry_fixed_one_program_set(monkeypatch):
    calls = []

    class T:
        def __init__(self, shape, addr):
            self.shape, self.addr = tuple(shape), addr

        def is_allocated(self):
            return True

        def buffer_address(self):
            return self.addr

    n = [100]

    def new(shape):
        n[0] += 1
        return T(shape, n[0])

    def rec(op, *a):
        calls.append((op,) + a)

    fake = types.SimpleNamespace(
        uint32="u32", bfloat16="bf16", ROW_MAJOR_LAYOUT="RM", TILE_LAYOUT="TILE", ReplicateTensorToMesh=lambda m: None,
        copy_host_to_device_tensor=lambda h, d: rec("h2d", d.shape),
        to_layout=lambda t, lay, **k: (rec("to_layout", t.shape, lay), new(t.shape))[1],
        reshape=lambda t, s, **k: (rec("reshape", t.shape, tuple(s)), new(s))[1],
        concat=lambda ts, dim, **k: (rec("concat", tuple(t.shape for t in ts), dim), new([sum(t.shape[0] for t in ts), ts[0].shape[1]]))[1],
        bringup=types.SimpleNamespace(embedding=lambda i, t, **k: (rec("embedding", i.shape, t.shape), new([1, i.shape[1], t.shape[1]]))[1]),
    )  # fmt: skip
    monkeypatch.setattr(A, "ttnn", fake)
    monkeypatch.setattr(A, "from_torch", lambda t, **k: T(t.shape, 0))
    monkeypatch.setattr(A, "to_rm", lambda t, **k: (rec("to_rm", t.shape), new(t.shape))[1])
    monkeypatch.setattr(A, "sub_cores", lambda *a: None)
    monkeypatch.setattr(A, "max_grid", lambda *a: None)
    monkeypatch.setattr(A, "dealloc", lambda t: None)
    chips = 32
    wc = object.__new__(A.TtWindowCache)
    wc.geo = types.SimpleNamespace(tp=8, sp=4)
    wc.mesh = None
    # (a real WindowTables shell: _ring_carry_fixed writes its ids through WindowTables.write_carry_ids since trace B step 3, 16117e7962e)
    wc.tables = object.__new__(A.WindowTables)
    wc.tables.mesh, wc.tables.carry_ids, wc.tables.carry_zero = None, T((1, WINDOW), 1), T((32, 512), 2)
    wc.tables.carry_ids_cur = None
    wc._gather_all = lambda t: (rec("gather", t.shape), new([1, 1, chips * t.shape[2], t.shape[3]]))[1]
    sigs = set()
    g = torch.Generator().manual_seed(1)
    for trial in range(50):
        own = [
            None if int(torch.randint(0, 2, (1,), generator=g)) else int(torch.randint(0, chips, (1,), generator=g))
            for _ in range(6)
        ]
        ring = _ring_book(own)
        ring.t = T((1, 1, RING, 512), 3)
        calls.clear()
        start = 32 * int(torch.randint(1, 3000, (1,), generator=g))
        out = wc._ring_carry_fixed(ring, start, int(torch.randint(0, start, (1,), generator=g)) if trial % 2 else 0)
        assert out.shape == (1, 1, WINDOW, 512)
        sigs.add(tuple(c for c in calls if c[0] != "h2d"))
    assert len(sigs) == 1, sigs
    (sig,) = sigs
    assert ("embedding", (1, WINDOW), (chips * RING + 32, 512)) in sig and ("gather", (1, 1, RING, 512)) in sig
