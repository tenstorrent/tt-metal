# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""PONE_P_SHARE_KBUF (tail 12-04, the B=16 DRAM blocker g4i2), G0 without a device: a sibling chunk size's indexer takes the main model's
capacity-sized ring gathered-key buffers by reference (tt/indexer.share_kbuf), so the 1024 lane's state setup allocates none of its own;
indexers whose buffers would differ are refused, and a shared buffer of the wrong shape / dtype is refused at setup. Default off. Needs
ttnn importable (the indexer module); no device is opened.

Run: python -m pytest --noconftest models/demos/deepseek_v41_flash_d_p/tests/test_share_kbuf_cpu.py
"""

import ast

import pytest

IX = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.indexer")

BF8 = getattr(IX.ttnn, "bfloat8_b", "bfloat8_b")
BF16 = getattr(IX.ttnn, "bfloat16", "bfloat16")


class _T:
    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), dtype


class _Cache:
    def __init__(self, rows, ratio=2, width=128):
        self.rows, self.ratio, self.width, self.tp_axis = rows, ratio, width, None


def _alloc(monkeypatch):
    made = []

    def from_torch(x, dtype=None, **kw):
        t = _T(x.shape, dtype)
        made.append(t)
        return t

    monkeypatch.setattr(IX, "from_torch", from_torch)
    monkeypatch.setattr(IX.ttnn, "ReplicateTensorToMesh", lambda mesh: None, raising=False)
    return made


def _ix(cls=None, mesh="mesh", hd=128, k_dtype=BF8, ratio=2, sp=8, chunk=5120):
    ix = object.__new__(cls or IX.TtIndexer)
    ix.mesh, ix.hd, ix.k_dtype, ix.ratio, ix.sp, ix.chunk = mesh, hd, k_dtype, ratio, sp, chunk
    ix._kbuf, ix._bsel, ix._cs, ix.bsel_ok = {}, {}, None, False
    return ix


def test_flag_default_off(monkeypatch):
    monkeypatch.delenv("PONE_P_SHARE_KBUF", raising=False)
    assert not IX.share_kbuf_on()
    monkeypatch.setenv("PONE_P_SHARE_KBUF", "1")
    assert IX.share_kbuf_on()


def test_lane_reuses_the_main_buffer(monkeypatch):
    made = _alloc(monkeypatch)
    main, lane = _ix(chunk=5120), _ix(chunk=1024)
    cache = _Cache(rows=1024)  # (capacity 1024 // 2 x 8 = 4096)
    main.setup(cache)
    assert len(made) == 1 and made[0].shape == (1, 1, 4096, 128) and made[0].dtype == BF8
    IX.share_kbuf(lane, main)
    lane.setup(cache)
    assert len(made) == 1, "the lane allocated its own key buffer"
    assert lane._kbuf[4096] is main._kbuf[4096] and lane.kbuf_shared


def test_lane_first_then_main_reuses(monkeypatch):
    made = _alloc(monkeypatch)
    main, lane = _ix(chunk=5120), _ix(chunk=1024)
    IX.share_kbuf(lane, main)
    lane.setup(_Cache(rows=512))
    main.setup(_Cache(rows=512))
    assert len(made) == 1 and main._kbuf[2048] is lane._kbuf[2048]
    main.setup(_Cache(rows=1024))  # (another capacity: one more buffer, seen by both)
    assert len(made) == 2 and lane._kbuf[4096] is made[1]


def test_without_the_share_each_indexer_allocates(monkeypatch):
    made = _alloc(monkeypatch)
    main, lane = _ix(chunk=5120), _ix(chunk=1024)
    main.setup(_Cache(rows=1024))
    lane.setup(_Cache(rows=1024))
    assert len(made) == 2 and main._kbuf[4096] is not lane._kbuf[4096]


@pytest.mark.parametrize(
    "kw",
    [dict(hd=64), dict(k_dtype=BF16), dict(ratio=1), dict(sp=4), dict(mesh="other"), dict(cls="cand")],
)
def test_share_refuses_a_different_buffer(kw):
    main = _ix()
    if kw.get("cls") == "cand":
        kw = dict(cls=IX.TtCandidateIndexer)
    lane = _ix(chunk=1024, **kw)
    with pytest.raises(AssertionError, match="PONE_P_SHARE_KBUF"):  # allow-pytest.raises: --noconftest G0
        IX.share_kbuf(lane, main)
    assert lane._kbuf is not main._kbuf


def test_share_refuses_no_main_indexer():
    with pytest.raises(AssertionError, match="no indexer"):  # allow-pytest.raises: --noconftest G0
        IX.share_kbuf(_ix(), None)


def test_setup_refuses_a_wrong_shared_buffer(monkeypatch):
    _alloc(monkeypatch)
    main, lane = _ix(), _ix(chunk=1024)
    IX.share_kbuf(lane, main)
    main._kbuf[4096] = _T((1, 1, 4096, 64), BF8)  # (a buffer of another width under the same capacity)
    with pytest.raises(AssertionError, match="PONE_P_SHARE_KBUF"):  # allow-pytest.raises: --noconftest G0
        lane.setup(_Cache(rows=1024))
    main._kbuf[4096] = _T((1, 1, 4096, 128), BF16)
    with pytest.raises(AssertionError, match="PONE_P_SHARE_KBUF"):  # allow-pytest.raises: --noconftest G0
        lane.setup(_Cache(rows=1024))


def test_model_shares_only_for_a_sibling_under_the_flag():
    """the block's wiring (tt/model.py TtDS41Block.__init__): share_kbuf(self.indexer, size_of.blocks[i].indexer) under
    ``size_of is not None and share_kbuf_on()``, inside the index-source branch (a structural check: no model is built here)
    """
    import os

    with open(
        os.path.join(os.path.dirname(IX.__file__), "model.py")
    ) as f:  # (tt/model.py itself does not import under the stub)
        mod = ast.parse(f.read())
    (cls,) = [n for n in mod.body if isinstance(n, ast.ClassDef) and n.name == "TtDS41Block"]
    (tree,) = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "share_kbuf_on" in ast.unparse(node.test):
            assert ast.unparse(node.test) == "size_of is not None and share_kbuf_on()", ast.unparse(node.test)
            calls = [ast.unparse(n) for n in ast.walk(node) if isinstance(n, ast.Call)]
            hits += [c for c in calls if c.startswith("share_kbuf(")]
    assert hits == ["share_kbuf(self.indexer, size_of.blocks[i].indexer)"], hits
