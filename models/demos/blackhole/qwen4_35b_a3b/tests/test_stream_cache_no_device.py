# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Stream-experts build cache (``experts_stream/cache.py``), host only: a cache hit hands out exactly the tensors a fresh conversion makes (bit for bit: values, shape,
dtype, layout and the tensorbin bytes), skips the conversion, and every part of the key forces a reconversion; a torn / unwritable / disabled cache never changes the result."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.convert import store  # sets the mock cluster descriptor: host tensors only
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stream as xs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import cache

BANKS = 2
GEO = SimpleNamespace(hidden=256, inter=128, local_experts=3)
SRC = {"experts_w0_w1": {"sha256": "aa"}, "experts_w2": {"sha256": "bb"}}
WEIGHTS_ROOT = Path("/home/ttuser/ssinghal/qwen4_weights_dev/full_chain_1")


def weights(seed=0, geo=GEO):
    g = torch.Generator().manual_seed(seed)
    e, h, i = geo.local_experts, geo.hidden, geo.inter
    return tuple(torch.randn(*s, generator=g).to(torch.bfloat16) for s in ((e, h, i), (e, h, i), (e, i, h)))


class Conv:
    """The ``convert`` callable of a StreamWeights; counts how often the conversion runs."""

    def __init__(self, seed=0):
        self.n, self.seed = 0, seed

    def __call__(self):
        self.n += 1
        return weights(self.seed)


def fresh(banks=BANKS, seed=0):
    w0, w1, w2 = weights(seed)
    return store.to_host(xs.gate_up_layout(w0, w1, banks), "bfp4", "tile"), store.to_host(
        xs.down_layout(w2, banks), "bfp4", "tile"
    )


def make(tmp_path, conv, src=SRC, **kw):
    return cache.StreamWeights("layer00", 0, GEO, src, conv, cache_dir=tmp_path, **kw)


def dump_bytes(host, path: Path) -> bytes:
    ttnn.dump_tensor(str(path), host)
    return path.read_bytes()


def assert_same(a, b):
    assert tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and a.layout == b.layout
    assert torch.equal(ttnn.to_torch(a), ttnn.to_torch(b))


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(cache.ENV, raising=False)
    monkeypatch.delenv(cache.DIR_ENV, raising=False)
    cache.code_digest.cache_clear()
    yield
    cache.code_digest.cache_clear()


def test_hit_is_bit_identical_to_a_fresh_conversion_and_skips_it(tmp_path):
    conv = Conv()
    sw = make(tmp_path, conv)
    first = sw.hosts(BANKS)
    assert (sw.last, conv.n) == ("miss", 1)
    want = fresh()
    for got in (first, make(tmp_path, conv).hosts(BANKS)):  # the converted one, then the loaded one
        for g, w in zip(got, want):
            assert_same(g, w)
    assert conv.n == 1, "the second build converted again"
    again = make(tmp_path, conv)
    got = again.hosts(BANKS)
    assert again.last == "hit" and conv.n == 1
    d = tmp_path / "layer00"
    for k, (g, w) in zip(("gu", "dn"), zip(got, want)):  # the stored bytes are the tensorbin of the fresh tensor
        assert (d / f"chip0.{k}.tensorbin").read_bytes() == dump_bytes(w, tmp_path / f"want_{k}.tensorbin")
        assert dump_bytes(g, tmp_path / f"got_{k}.tensorbin") == dump_bytes(w, tmp_path / f"want_{k}.tensorbin")
    assert sorted(p.name for p in d.iterdir()) == ["chip0.dn.tensorbin", "chip0.gu.tensorbin", "chip0.json"]


def test_loaded_hosts_replay_like_converted_ones(tmp_path):
    """``mesh_slices`` compares (shape, dtype, layout, memory config) of the slices' uploads: a hit on one slice and a miss on another must not mismatch."""
    mesh = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=BANKS))
    miss = make(tmp_path, Conv()).hosts(BANKS)
    hit = make(tmp_path, Conv()).hosts(BANKS)
    for a, b in zip(miss, hit):
        mc = xs.stream_memory_config(mesh, int(a.shape[0]))
        assert mesh_slices._sig(a, mc) == mesh_slices._sig(b, mc)


def test_the_stored_layout_does_not_depend_on_the_memory_config(tmp_path):
    """Not stored: the DRAM-sharded placement is applied at ``to_device`` (what ``from_torch(device=..., memory_config=...)`` builds on the host first)."""
    mesh = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=BANKS))
    w0, w1, w2 = weights()
    layout = xs.gate_up_layout(w0, w1, BANKS)
    with_mc = ttnn.from_torch(
        layout,
        dtype=ttnn.bfloat4_b,
        layout=ttnn.TILE_LAYOUT,
        memory_config=xs.stream_memory_config(mesh, layout.shape[0]),
    )
    assert_same(with_mc, make(tmp_path, Conv()).hosts(BANKS)[0])


@pytest.mark.parametrize("what", ["src", "banks", "layout_version", "code_layout", "code_loader", "format"])
def test_every_part_of_the_key_forces_a_reconversion(tmp_path, monkeypatch, what):
    conv = Conv()
    make(tmp_path, conv).hosts(BANKS)
    assert conv.n == 1
    banks, kw, src, geo = BANKS, {}, SRC, GEO
    if what == "src":
        src = {**SRC, "experts_w2": {"sha256": "cc"}}  # the converter file changed
    elif what == "banks":
        banks = 1
    elif what == "layout_version":
        monkeypatch.setattr(cache, "LAYOUT_VERSION", cache.LAYOUT_VERSION + 1)
    elif what == "format":
        monkeypatch.setattr(cache, "FORMAT", cache.FORMAT + 1)
    elif what == "code_layout":
        orig = xs.gate_up_layout

        def gate_up_layout(w0, w1, banks):  # a changed layout function (same body here: the SOURCE is what is hashed)
            return orig(w0, w1, banks)

        monkeypatch.setattr(xs, "gate_up_layout", gate_up_layout)
        cache.code_digest.cache_clear()
    elif what == "code_loader":
        kw["code"] = (weights,)  # the caller's loader is part of the conversion
    sw = cache.StreamWeights("layer00", 0, geo, src, conv, cache_dir=tmp_path, **kw)
    sw.hosts(banks)
    assert (sw.last, conv.n) == ("stale", 2), what
    sw2 = cache.StreamWeights("layer00", 0, geo, src, conv, cache_dir=tmp_path, **kw)
    sw2.hosts(banks)  # the entry was overwritten with the new key
    assert (sw2.last, conv.n) == ("hit", 2)


def test_geometry_values_are_in_the_key(tmp_path):
    conv = Conv()
    make(tmp_path, conv).hosts(BANKS)
    other = SimpleNamespace(hidden=GEO.hidden, inter=GEO.inter, local_experts=GEO.local_experts + 1)
    sw = cache.StreamWeights("layer00", 0, other, SRC, Conv(), cache_dir=tmp_path)
    assert sw.key(BANKS) != make(tmp_path, conv).key(BANKS)


def test_a_stale_conversion_is_not_served_after_the_key_changes_back_and_forth(tmp_path):
    a, b = Conv(0), Conv(1)  # different weights behind the two sources
    src_b = {**SRC, "experts_w0_w1": {"sha256": "zz"}}
    make(tmp_path, a).hosts(BANKS)
    got_b = make(tmp_path, b, src=src_b).hosts(BANKS)
    for g, w in zip(got_b, fresh(seed=1)):
        assert_same(g, w)
    back = make(tmp_path, a)
    for g, w in zip(back.hosts(BANKS), fresh(seed=0)):  # source A again: reconverted, not B's tensors
        assert_same(g, w)
    assert back.last == "stale" and a.n == 2


def test_torn_or_missing_entries_reconvert(tmp_path):
    conv = Conv()
    make(tmp_path, conv).hosts(BANKS)
    d = tmp_path / "layer00"
    gu = d / "chip0.gu.tensorbin"
    gu.write_bytes(gu.read_bytes()[:-8])  # a short file
    sw = make(tmp_path, conv)
    sw.hosts(BANKS)
    assert (sw.last, conv.n) == ("stale", 2)
    (d / "chip0.json").write_text("{not json")  # a half-written marker
    sw = make(tmp_path, conv)
    sw.hosts(BANKS)
    assert (sw.last, conv.n) == ("miss", 3)
    (d / "chip0.dn.tensorbin").unlink()  # a file gone
    (d / "chip0.json").unlink()
    sw = make(tmp_path, conv)
    got = sw.hosts(BANKS)
    assert (sw.last, conv.n) == ("miss", 4)
    for g, w in zip(got, fresh()):
        assert_same(g, w)
    assert make(tmp_path, conv).hosts(BANKS) and conv.n == 4  # and the entry is whole again


def test_check_reports_what_the_next_build_would_do_without_reading_tensors(tmp_path):
    conv = Conv()
    assert make(tmp_path, conv).check(BANKS) == "no entry"
    make(tmp_path, conv).hosts(BANKS)
    assert make(tmp_path, conv).check(BANKS) == "hit"
    assert make(tmp_path, conv, src={**SRC, "experts_w2": {"sha256": "cc"}}).check(BANKS) == "stale: src"
    assert make(tmp_path, conv).check(1).startswith("stale: banks")
    gu = tmp_path / "layer00" / "chip0.gu.tensorbin"
    gu.write_bytes(gu.read_bytes()[:-8])
    assert make(tmp_path, conv).check(BANKS) == "torn: chip0.gu.tensorbin"
    assert conv.n == 1, "check converted"


def test_modes_ro_and_off_never_write_and_off_never_reads(tmp_path, monkeypatch):
    monkeypatch.setenv(cache.ENV, "ro")
    conv = Conv()
    for _ in range(2):
        for g, w in zip(make(tmp_path, conv).hosts(BANKS), fresh()):
            assert_same(g, w)
    assert conv.n == 2 and not any(tmp_path.glob("layer00/*")), "ro mode wrote"
    monkeypatch.setenv(cache.ENV, "1")
    make(tmp_path, conv).hosts(BANKS)  # rw: writes
    assert (tmp_path / "layer00" / "chip0.json").is_file()
    monkeypatch.setenv(cache.ENV, "0")
    sw = make(tmp_path, conv)
    sw.hosts(BANKS)
    assert (sw.mode, sw.last, conv.n) == ("off", "miss", 4), "off mode read the cache"


def test_an_unwritable_cache_is_a_warning_not_an_error(tmp_path, capsys):
    (tmp_path / "file").write_text("x")
    conv = Conv()
    before = cache.STATS["write_failed"]
    got = cache.StreamWeights("layer00", 0, GEO, SRC, conv, cache_dir=tmp_path / "file" / "sub").hosts(BANKS)
    for g, w in zip(got, fresh()):
        assert_same(g, w)
    assert cache.STATS["write_failed"] == before + 1 and "not written" in capsys.readouterr().out


def test_default_dir_is_a_sibling_of_the_converter_root(monkeypatch):
    assert cache.default_dir(Path("/w/full_chain_1")) == Path("/w/full_chain_1.stream_cache")
    monkeypatch.setenv(cache.DIR_ENV, "/elsewhere")
    assert cache.default_dir(Path("/w/full_chain_1")) == Path("/elsewhere")


@pytest.mark.parametrize("value,mode", [(None, "rw"), ("1", "rw"), ("ro", "ro"), ("0", "off"), ("off", "off")])
def test_mode_parsing(monkeypatch, value, mode):
    if value is not None:
        monkeypatch.setenv(cache.ENV, value)
    assert cache.mode() == mode


@pytest.mark.skipif(
    not (WEIGHTS_ROOT / "layer00" / "experts_w2" / "manifest.json").is_file(), reason="no converted weights"
)
def test_real_layer_cached_equals_converted_bit_for_bit(tmp_path):
    """The real converter files of layer 0, chip 0 through the production source (``layer.stream_weights_source``): the CPU conversion path vs the cache."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import experts_stock as es
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import CFG

    geo = es.Geo.from_config(CFG, ep=4, chip=0)
    unit = L.Unit(0, WEIGHTS_ROOT)
    sw = L.stream_weights_source(unit, 0, geo)
    assert sw.dir == WEIGHTS_ROOT.with_name(WEIGHTS_ROOT.name + ".stream_cache") / "layer00"
    sw.dir = tmp_path / "layer00"  # never write next to the real weights from a test
    banks = 8
    w0, w1, w2 = L.stream_weights_from_files(unit, 0, geo)
    want = (
        store.to_host(xs.gate_up_layout(w0, w1, banks), "bfp4", "tile"),
        store.to_host(xs.down_layout(w2, banks), "bfp4", "tile"),
    )
    del w0, w1, w2
    miss = sw.hosts(banks)
    hit = L.stream_weights_source(unit, 0, geo)
    hit.dir = sw.dir
    got = hit.hosts(banks)
    assert (sw.last, hit.last) == ("miss", "hit")
    for a, b, w in zip(miss, got, want):
        assert_same(a, w)
        assert_same(b, w)
    key = sw.key(banks)
    assert key["src"]["experts_w0_w1"]["sha256"] == unit.entry("experts_w0_w1")["files"]["0"]["sha256"]
    print({p.name: p.stat().st_size for p in sw.dir.iterdir()})


# ---- the cache is reachable only on the QWEN4_MOE_STREAM=1 path: the default weight load and the OFF arm never see it ----------------


def _shard_with_fakes(monkeypatch, live=4, stream_rows=None):
    """``layer.MoeShard.__init__`` with every collaborator faked: returns (what MoeBlock was given, the calls of ``stream_weights_source``)."""
    from types import SimpleNamespace

    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    calls, built = [], {}

    class Block:
        def __init__(self, mesh, experts, bw, chip, opts, routed_weights=None):
            built.update(opts=opts, routed_weights=routed_weights)

    def source(unit, chip, geo):
        calls.append((unit, chip, geo))
        return "SOURCE"

    geo = SimpleNamespace(hidden=256, inter=128, local_experts=3)
    monkeypatch.setattr(L.es.Geo, "from_config", classmethod(lambda cls, cfg, ep, chip, **kw: geo))
    monkeypatch.setattr(L, "block_weights_from_files", lambda cfg, unit, chip: "BW")
    monkeypatch.setattr(L, "FileExperts", lambda *a, **kw: "SE")
    monkeypatch.setattr(L.mb, "MoeBlock", Block)
    monkeypatch.setattr(L.moe_front_flag, "report_effective", lambda blk: None)
    monkeypatch.setattr(L, "stream_weights_source", source)
    L.MoeShard("mesh", "unit", "cfg", 2, live=live, stream_rows=stream_rows)
    return built, calls


def test_flag_unset_never_builds_a_cache_source(monkeypatch):
    for k in ("QWEN4_MOE_STREAM", "QWEN4_MOE_FRONT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(cache.ENV, "1")  # the cache's own switches change nothing without the stream flag
    monkeypatch.setenv(cache.DIR_ENV, "/nonexistent/never")
    built, calls = _shard_with_fakes(monkeypatch)
    assert calls == [] and built["routed_weights"] is None and not built["opts"].stream


def test_flag_off_values_never_build_a_cache_source(monkeypatch):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "0")
    built, calls = _shard_with_fakes(monkeypatch)
    assert calls == [] and built["routed_weights"] is None


def test_stream_on_builds_exactly_one_cache_source_per_shard(monkeypatch):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    monkeypatch.delenv("QWEN4_MOE_FRONT", raising=False)
    built, calls = _shard_with_fakes(monkeypatch)
    assert (
        [(u, c) for u, c, _ in calls] == [("unit", 2)] and built["routed_weights"] == "SOURCE" and built["opts"].stream
    )


def test_stream_rows_above_the_guard_run_the_stock_block_without_a_cache_source(monkeypatch):
    monkeypatch.setenv("QWEN4_MOE_STREAM", "1")
    built, calls = _shard_with_fakes(monkeypatch, live=16, stream_rows=16)
    assert calls == [] and built["routed_weights"] is None and not built["opts"].stream


def test_the_cache_module_is_not_even_imported_without_the_flag(tmp_path):
    """A fresh interpreter: the layer / block / model-build modules and a flag-unset MoeShard leave ``experts_stream.cache`` unimported and its directory uncreated."""
    import inspect
    import subprocess
    import sys

    code = f"""
import os, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[5])!r})
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer, model_build
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream import block
name = "models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.experts_stream.cache"
assert name not in sys.modules, "imported by the plain imports"
class MP:
    def setattr(self, obj, attr, value): setattr(obj, attr, value)
{inspect.getsource(_shard_with_fakes)}
_shard_with_fakes(MP())
assert name not in sys.modules, "imported by a flag-unset MoeShard"
assert not os.path.exists({str(tmp_path / "never")!r})
print("OK")
"""
    env = {k: v for k, v in os.environ.items() if k not in ("QWEN4_MOE_STREAM", "QWEN4_MOE_FRONT")}
    env[cache.DIR_ENV] = str(tmp_path / "never")
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=240)
    assert out.returncode == 0 and "OK" in out.stdout, out.stdout[-800:] + out.stderr[-1500:]
