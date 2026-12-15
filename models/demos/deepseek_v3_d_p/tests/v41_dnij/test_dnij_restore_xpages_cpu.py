# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DS41F-0178 #1b DNIJ_RESTORE_XPAGES, host side (no device): the export page segments of a restored chunk land every
entry row and every index key exactly where the current writers put them (_write_entry_halves' halves; _write_keys_runs
for keys in idx_chip_order, idx_block_writes for natural keys), for chunks at several places, both slots, all 4 sources.
"""

import types

import pytest

from models.demos.deepseek_v3_d_p.tt.v41 import kv_export as ke
from models.demos.deepseek_v3_d_p.tt.v41.dnij import restore_pages as rp

CHUNK, S, IC, U = 5120, 16 * 5120, 512, 2


class _T:
    def __init__(self, shape):
        self.shape = list(shape)


def _setup():
    exp = types.SimpleNamespace(
        max_seq_len=S,
        ent2=_T([U * 3, 1, S // 2, 512]),
        ent1=_T([U, 1, S, 512]),
        idx2=_T([U * 3, 1, S // 2, 128]),
        idx1=_T([U, 1, S, 128]),
        sources2=[2, 8, 14],
    )
    exp.ent_batch = lambda slot, src: (slot * 3 + exp.sources2.index(src)) if src in exp.sources2 else slot
    comp = {i: types.SimpleNamespace(ckv=types.SimpleNamespace(ratio=2)) for i in (2, 8, 14)}
    comp[20] = types.SimpleNamespace(ckv=types.SimpleNamespace(ratio=1))
    rt = types.SimpleNamespace(sources=[2, 8, 14, 20], chunk_size=CHUNK)
    return rt, types.SimpleNamespace(compress=comp), types.SimpleNamespace(export=exp)


def _record(rt, st, start, xk_sources):
    """The gathered record's layout as _export_groups makes it: 512 group = each source's two halves in order; 128 group =
    the "xk" sources' keys, then the "nk" ones. Returns (ents, keys, key content {(source, record row): key index w}).
    """
    ents, keys, content, o512, o128 = {}, {}, {}, 0, 0
    for i in rt.sources:
        n = CHUNK // st.compress[i].ckv.ratio
        for c in (0, 1):
            ents[("xe", i, c)] = (o512, n // 2)
            o512 += n // 2
    for kind in ("xk", "nk"):
        for i in rt.sources:
            if (i in xk_sources) != (kind == "xk"):
                continue
            ratio = st.compress[i].ckv.ratio
            n, e0 = CHUNK // ratio, start // ratio
            S2 = S // ratio // 2
            order = ke.idx_chip_order(e0, n, IC, S2) if kind == "xk" else list(range(n))
            keys[(kind, i)] = (o128, n)
            for p, w in enumerate(order):
                content[(i, o128 + p)] = e0 + w
            o128 += n
    return ents, keys, content


def _want_key_rows(e0, n, S2):
    """{key w: export row} as the writers land them (idx_block_writes)."""
    out = {}
    for lo, hi, row in ke.idx_block_writes(e0, n, IC, S2):
        for k in range(lo, hi):
            out[e0 + k] = row + (k - lo)
    return out


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("q", [0, 1, 3, 7])
@pytest.mark.parametrize("xk", [(2, 8, 14), ()])
def test_export_segments_land_where_the_writers_do(slot, q, xk):
    rt, st, kv = _setup()
    start = q * CHUNK
    ents, keys, content = _record(rt, st, start, set(xk))
    eseg, kseg = rp.export_segments(rt, st, kv, slot, start, ents, keys, IC)
    exp = kv.export
    # entries: one segment a half, at _write_entry_halves' rows
    assert len(eseg) == 2 * len(rt.sources)
    for (t, s0, d0, n), i, c in zip(eseg, [i for i in rt.sources for _ in (0, 1)], [0, 1] * len(rt.sources)):
        ratio = st.compress[i].ckv.ratio
        e0, nn, S2 = start // ratio, CHUNK // ratio, S // ratio // 2
        ent = exp.ent2 if ratio == 2 else exp.ent1
        assert t is ent and (s0, n) == ents[("xe", i, c)]
        assert d0 == exp.ent_batch(slot, i) * ent.shape[2] + c * S2 + e0 // 2 and n == nn // 2
    # keys: emulate the tile copies row by row and compare every key's export (batch, row) with the writers'
    TW = 4
    got = {}
    for t, s0, d0, n in kseg:
        assert s0 % TW == 0 and d0 % TW == 0 and n % TW == 0
        TR = t.shape[2] // 32
        for r in range(n // TW * 32):
            src_row = s0 // TW * 32 + r
            flat = d0 // TW + r // 32
            b, row = flat // TR, (flat % TR) * 32 + r % 32
            i = next(
                i
                for i in rt.sources
                if (("xk", i) in keys or ("nk", i) in keys)
                and keys.get(("xk", i), keys.get(("nk", i)))[0]
                <= src_row
                < sum(keys.get(("xk", i), keys.get(("nk", i))))
            )
            got[(i, content[(i, src_row)])] = (t, b, row)
    for i in rt.sources:
        ratio = st.compress[i].ckv.ratio
        e0, n, S2 = start // ratio, CHUNK // ratio, S // ratio // 2
        idx_t = exp.idx2 if ratio == 2 else exp.idx1
        for w, row in _want_key_rows(e0, n, S2).items():
            assert got.pop((i, w)) == (idx_t, exp.ent_batch(slot, i), row), (i, w)
    assert not got


def test_export_segments_refuse_a_short_piece():
    rt, st, kv = _setup()
    ents, keys, _ = _record(rt, st, CHUNK, {2, 8, 14})
    ents[("xe", 8, 1)] = (ents[("xe", 8, 1)][0], 1279)
    with pytest.raises(RuntimeError):
        rp.export_segments(rt, st, kv, 0, CHUNK, ents, keys, IC)
