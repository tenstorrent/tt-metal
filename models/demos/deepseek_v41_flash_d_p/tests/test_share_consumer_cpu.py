# pone share step 5, G0 (CPU, no device, ttnn never imported: a permissive stub stands in): P's consumer of rel7's resident
# routed experts (DS41_EXPERTS_SRC=rel7 -> weight_source.experts(layer) -> build_moe_block_layer(.., shared=dict)).
#   * TtMoEBlockV2Layer(shared=...) binds rel7's w0_w1 / w2 as is (no P routed copy: _routed never runs), takes P's router-row order
#     from the dict's perm (rel7's moe_place.p_router_perm) and builds its block with FlatLayoutOptions(ring_source=40, no
#     weights_nk); the block cache key carries the ring (an own-layout layer never shares a ring layer's block)
#   * refusals: no perm / not a permutation / ring != 40 / non-bfp4 dtype; build_moe_block_layer forwards shared only on
#     MOE_BLOCK_SRC=block
#   * the default (shared None) path is unchanged: _routed runs, FlatLayoutOptions(weights_nk=True, ring_source=0)
#
#   cd <tree> && PYTHONPATH=<tree> pytest --noconftest -q models/demos/deepseek_v41_flash_d_p/tests/test_share_consumer_cpu.py
import importlib.abc
import importlib.machinery
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

raises = pytest.raises  # allow-pytest.raises: run with --noconftest (CPU, no repo conftest fixtures)


class _D:
    """Anything ttnn: attribute / call chains, comparable by name."""

    def __init__(self, n="ttnn"):
        self._n = n

    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return _D(f"{self._n}.{a}")

    def __call__(self, *a, **k):
        return _D(f"{self._n}()")

    def __eq__(self, o):
        return isinstance(o, _D) and o._n == self._n

    def __hash__(self):
        return hash(self._n)

    def __iter__(self):
        return iter(())

    def __mro_entries__(self, bases):
        return (object,)

    def __repr__(self):
        return f"<{self._n}>"


class _Mod(types.ModuleType):
    def __getattr__(self, a):
        if a.startswith("__"):
            raise AttributeError(a)
        return _D(f"{self.__name__}.{a}")


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, name, path, target=None):
        if name == "ttnn" or name.startswith("ttnn.") or name == "tracy" or name.startswith("tracy."):
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def create_module(self, spec):
        return _Mod(spec.name)

    def exec_module(self, m):
        m.__path__ = []


@pytest.fixture(scope="module")
def A():
    assert "ttnn" not in sys.modules or isinstance(sys.modules["ttnn"], _Mod), "a real ttnn is loaded: run alone"
    sys.meta_path.insert(0, _Finder())
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter

    return moe_block_v2_adapter


def _perm_samecol(layer):
    """rel7's moe_place.p_router_perm under the shipped samecol placement (pure python)."""
    spec = importlib.util.spec_from_file_location(
        "moe_place_share_g0",
        Path(__file__).resolve().parents[2] / "blackhole/deepseek_v41_flash/tt/moe_place.py",
    )
    mp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mp)
    import os

    os.environ["DSV41_MOE_PLACE"] = str(
        Path(__file__).resolve().parents[2] / "blackhole/deepseek_v41_flash/configs/moe_place_samecol.json"
    )
    try:
        return mp.p_router_perm(layer)
    finally:
        del os.environ["DSV41_MOE_PLACE"]


class _Rec:
    """The fork's ops as the adapter's block() builds them: records FlatLayoutOptions / MoEBlock calls."""

    def __init__(self):
        self.layouts, self.blocks = [], []
        rec = self

        class _Opts:
            def __init__(self, **kw):
                rec.layouts.append(kw)
                self.kw = kw

        self.FlatLayoutOptions = _Opts
        self.MoEBlockConfig = lambda **kw: types.SimpleNamespace(**kw)
        self.MoEBlockResources = lambda *a: types.SimpleNamespace(a=a)
        self.max_grid = lambda: (11, 10)


def _layer(A, monkeypatch, shared, ring_ok=True):
    rec = _Rec()
    monkeypatch.setattr(A, "_mb", lambda: rec)
    monkeypatch.setattr(A, "block_dims", lambda cfg: ("dims", "clamped_silu"))
    monkeypatch.setattr(A, "block_dtypes", lambda: types.SimpleNamespace(routed_weights=A.ttnn.bfloat4_b))
    monkeypatch.setattr(A, "_apply_core_cap", lambda mesh: None)
    monkeypatch.setattr(A, "x_min_piece_bytes", lambda: 8192)
    monkeypatch.setattr(A.ccl, "glue_fold", lambda: True)
    monkeypatch.setattr(A, "_BLOCKS", {})

    class _Blk:
        def __init__(self, *a, **kw):
            rec.blocks.append(kw)
            self.accumulators, self.splits, self.row_blocks, self.pad_rows = 1, 1, 1, 0
            self.expert_kw = {"layout": kw["layout"], "max_tokens_per_expert": kw["max_tokens_per_expert"]}
            self.arena_spec = types.SimpleNamespace(
                memory_config=types.SimpleNamespace(shard_spec=types.SimpleNamespace(shape=[1024]))
            )

    monkeypatch.setattr(A, "_ForkMoEBlock", _Blk)
    calls = {"routed": 0}

    def routed(self, blk):
        calls["routed"] += 1
        return "gidx_own", "w_gu_own", "w_d_own"

    monkeypatch.setattr(A.TtMoEBlockV2Layer, "_routed", routed)
    monkeypatch.setattr(A.TtMoEBlockV2Layer, "_plan", lambda self, blk: {"ring_source": self.ring})
    monkeypatch.setattr(A.TtMoEBlockV2Layer, "_expert_ids", lambda self: "gidx_rel7")
    st = {"MOE_HEAD": "fused", "EXPERTS_PRECISION": "glm", "EXPERTS_IMPL": "bfp4_mse"}
    monkeypatch.setattr(A.settings, "get", lambda k: st[k])
    mesh = types.SimpleNamespace(shape=(4, 8))
    cfg = types.SimpleNamespace(n_experts=384, dim=5120, inter=2304)
    layer = A.TtMoEBlockV2Layer(mesh, None, cfg, 3, 5120, shared=shared)
    return layer, rec, calls


def test_shared_binds_rel7_tensors(A, monkeypatch):
    perm = _perm_samecol(3)
    shared = {"w0_w1": "W01", "w2": "W2", "perm": perm, "ring": 40, "layout": "ring40", "fmt": "d_mse", "layer": 3}
    layer, rec, calls = _layer(A, monkeypatch, shared)
    assert calls["routed"] == 0, "P loaded its own routed copy"
    assert (layer.w_gu, layer.w_d, layer.gidx, layer.ring) == ("W01", "W2", "gidx_rel7", 40)
    assert layer.perm.tolist() == perm
    assert rec.layouts[-1] == {"weights_nk": False, "x_min_piece_bytes": 8192, "ring_source": 40}
    assert any(k[-1] == 40 for k in A._BLOCKS), "the block key carries the ring"


def _perm_default(layer):
    """rel7's moe_place.p_router_perm with no placement (the default, sequential layout)."""
    import os

    spec = importlib.util.spec_from_file_location(
        "moe_place_share_g0_default",
        Path(__file__).resolve().parents[2] / "blackhole/deepseek_v41_flash/tt/moe_place.py",
    )
    mp = importlib.util.module_from_spec(spec)
    saved = os.environ.pop("DSV41_MOE_PLACE", None)
    try:
        spec.loader.exec_module(mp)
        return mp.p_router_perm(layer)
    finally:
        if saved is not None:
            os.environ["DSV41_MOE_PLACE"] = saved


def test_shared_default_placement_is_p_own_order(A, monkeypatch):
    """Default placement (no DSV41_MOE_PLACE): rel7's perm is P's own ExpertMapping order, so the router rows are the
    ones P's own-layout layer uses (no relabel at all)."""
    from models.demos.deepseek_v41_flash_d_p.tt.moe_block_adapter import expert_permutation

    perm = _perm_default(7)
    own = expert_permutation(4, 8, 12).tolist()
    assert perm == own
    shared = {"w0_w1": "W01", "w2": "W2", "perm": perm, "ring": 40, "fmt": "d_mse", "layer": 7}
    layer, rec, calls = _layer(A, monkeypatch, shared)
    assert calls["routed"] == 0 and layer.perm.tolist() == own and layer.ring == 40
    layer_own, _, _ = _layer(A, monkeypatch, None)
    assert layer_own.perm.tolist() == layer.perm.tolist()


def test_default_path_unchanged(A, monkeypatch):
    layer, rec, calls = _layer(A, monkeypatch, None)
    assert calls["routed"] == 1 and layer.ring == 0
    assert (layer.w_gu, layer.w_d, layer.gidx) == ("w_gu_own", "w_d_own", "gidx_own")
    assert rec.layouts[-1] == {"weights_nk": True, "x_min_piece_bytes": 8192, "ring_source": 0}


@pytest.mark.parametrize(
    "bad",
    [
        {"w0_w1": "W01", "w2": "W2", "ring": 40},  # no perm
        {"w0_w1": "W01", "w2": "W2", "ring": 40, "perm": list(range(383)) + [0]},  # not a permutation
        {"w0_w1": "W01", "w2": "W2", "ring": 8, "perm": list(range(384))},  # another ring
    ],
)
def test_refusals(A, monkeypatch, bad):
    with raises(AssertionError):
        _layer(A, monkeypatch, bad)


def test_build_forwards_shared(A, monkeypatch):
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_adapter as MBA

    got = {}
    monkeypatch.setattr(A, "build_moe_block_v2_layer", lambda *a, **kw: got.update(kw) or "v2")
    monkeypatch.setattr(MBA.settings, "get", lambda k: {"MOE_BLOCK_SRC": "block"}[k])
    assert MBA.build_moe_block_layer(None, None, None, 0, 5120, shared={"x": 1}) == "v2" and got["shared"] == {"x": 1}
    monkeypatch.setattr(MBA.settings, "get", lambda k: {"MOE_BLOCK_SRC": "main"}[k])
    with raises(AssertionError):
        MBA.build_moe_block_layer(None, None, None, 0, 5120, shared={"x": 1})
    assert json.dumps(got["shared"])  # (plain data passes through)
