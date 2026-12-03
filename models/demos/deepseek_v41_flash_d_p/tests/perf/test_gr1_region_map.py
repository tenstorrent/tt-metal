# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GR.1 step 0 (diagnostic): the packed chunk's gather-engine regions and every device op between them, per layer.

One load (BATCH_SHARED, the gate's packed switches, the A/B test's load: tests/perf/test_gather_engine_ab.py). Per cell
(GR1_CELLS, default lanes4x2k_p1024000, lanes4x2k_p524288): two warm chunks, then one traced chunk: every top-level
ttnn / ttnn.bringup / ttnn.experimental call that launched a device op (op name, the model call site, inside a
region's compute block or not), the engine's region entry points (key, launched or skipped by the walk's estimate),
drains, the profile sections and the layer boundaries. Printed per layer: the region sequence and, between two
regions of the same layer, the ops that ran (none: the regions are back to back). The engine's own host calls a chunk
(tt/gather_engine.HOST_S) printed too.

    BRINGUP_CHUNK=8192 <the gate's packed switches> GR1_CELLS=lanes4x2k_p1024000 scripts/run_safe_pytest.sh --run-all \\
        --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gr1_region_map.py
"""

from __future__ import annotations

import functools
import importlib
import os
import sys
from collections import Counter

import pytest

from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import mesh_parametrize, spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("GR1_CELLS", "GE_CELLS", "GR1_RAW")
BATCH_LAYERS = "executed"
BATCH_MAX_SEQ = 1032192
SHIFT = 4096
SKIP = {"to_torch", "from_torch", "synchronize_device", "get_device_tensors", "deallocate"}


class Trace:
    def __init__(self):
        self.ev, self.on, self.undo, self.depth = [], False, [], 0

    def site(self):
        fr, where = sys._getframe(2), []
        while fr is not None and len(where) < 2:
            fn = fr.f_code.co_filename
            if "deepseek_v41_flash_d_p/tt/" in fn:
                where.append(f"{fn.split('/tt/')[-1]}:{fr.f_lineno}:{fr.f_code.co_name}")
            fr = fr.f_back
        return " < ".join(where) or "?"

    def wrap(self, mod, name, f):
        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt import cores

        me = self

        def g(*a, **k):
            if not me.on or me.depth:
                return f(*a, **k)
            me.depth += 1
            i0 = ttnn._ttnn.get_device_operation_id()
            try:
                return f(*a, **k)
            finally:
                me.depth -= 1
                n = ttnn._ttnn.get_device_operation_id() - i0
                if n > 0:
                    me.ev.append(("op", f"{mod.__name__.replace('ttnn.', '')}.{name}", me.site(), cores.in_region()))

        try:  # (the model reads some ops' docstrings: owned_keys._has_fork)
            functools.update_wrapper(g, f)
        except Exception:  # noqa: BLE001
            g.__doc__ = getattr(f, "__doc__", None)
        return g

    def __enter__(self):
        import ttnn

        for mod in (ttnn, ttnn.bringup.ds41, ttnn.experimental):
            for name in dir(mod):
                if name.startswith("_") or name in SKIP:
                    continue
                f = getattr(mod, name, None)
                if f is None or isinstance(f, type) or not callable(f) or type(f).__name__ == "module":
                    continue
                try:
                    setattr(mod, name, self.wrap(mod, name, f))
                    self.undo.append((mod, name, f))
                except (AttributeError, TypeError):
                    pass
        return self

    def __exit__(self, *exc):
        for mod, name, f in reversed(self.undo):
            setattr(mod, name, f)
        return False


def _summary(ev: list) -> str:
    """Per layer: the regions (launched L / skipped s) and the ops between two consecutive launched regions."""
    lines, layer, last_reg, between, secs = [], None, None, Counter(), []
    for e in ev:
        if e[0] == "layer":
            layer = e[1]
            last_reg, between = None, Counter()
            lines.append(f"== above: layer {layer} (on_layer fires at a layer's end)")
            continue
        if e[0] == "sec":
            secs.append(e[1])
            continue
        if e[0] == "region":
            _, key, launched = e
            if launched and last_reg is not None:
                tot = sum(between.values())
                lines.append(
                    f"   between {last_reg} -> {key}: {tot} ops"
                    + ("" if not tot else ": " + "; ".join(f"{k} x{v}" for k, v in between.most_common()))
                )
            lines.append(f"   REGION {key} {'launched' if launched else 'skipped/plain'}")
            if launched:
                last_reg, between = key, Counter()
            continue
        if e[0] == "call":
            lines.append(f"   call {e[1]}")
            continue
        if e[0] == "drain":
            between[f"DRAIN {e[1]}"] += 1
            continue
        if e[0] == "op" and last_reg is not None and not e[3] and not e[2].startswith("gather_engine.py"):
            between[f"{e[1]} @ {e[2].split(' < ')[0]}"] += 1
    return "\n".join(lines)


@mesh_parametrize(timeout_s=3600)
def test_gr1_region_map(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192"
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine, gather_hide

    SJ = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tests.perf.test_section_jitter")
    try:
        SJ = importlib.reload(SJ)
    except ImportError:
        pass
    v = os.environ.get("GR1_CELLS", "").strip()
    cells = [c for c in v.split(",") if c.strip()] if v else ["lanes4x2k_p1024000", "lanes4x2k_p524288"]
    layers = batch.run_layers(S, list(S.layers()), last_chunk=False)
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = -(-deploy // CHUNK) * CHUNK
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nslots = max(len(SJ.LENS[c.rsplit("_p", 1)[0]]) for c in cells)
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nslots))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    pos = [int(c.rsplit("_p", 1)[1]) for c in cells]
    text = PositionGolden(S, (nslots - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    tr = Trace()
    o_e, o_d = gather_hide.Hide._e_region, gather_hide.Hide.drain_for
    o_sig = profiler.signpost

    def e_region(self_, key, steps, section, oob=None, **kw):
        n0 = self_.eng.launches if self_.eng is not None else 0
        out = o_e(self_, key, steps, section, oob=oob, **kw)
        if tr.on:
            tr.ev.append(("region", str(key), self_.eng is not None and self_.eng.launches > n0))
        return out

    def drain_for(self_, s, kind="h"):
        if tr.on:
            tr.ev.append(("drain", f"{kind}{s}"))
        return o_d(self_, s, kind)

    def signpost(name, *a, **k):
        if tr.on and (not tr.ev or tr.ev[-1] != ("sec", name)):
            tr.ev.append(("sec", name))
        return o_sig(name, *a, **k)

    o_bk, o_sc = gather_hide.Hide.before_keys, gather_hide.Hide.score

    def before_keys(self_, s):
        if tr.on:
            tr.ev.append(("call", f"before_keys({s})"))
        return o_bk(self_, s)

    def score(self_, i, steps, **kw):
        if tr.on:
            tr.ev.append(("call", f"score({i}) eng={self_.eng is not None} e_score={getattr(self_, 'e_score', None)}"))
        return o_sc(self_, i, steps, **kw)

    monkeypatch.setattr(gather_hide.Hide, "before_keys", before_keys)
    monkeypatch.setattr(gather_hide.Hide, "score", score)
    monkeypatch.setattr(gather_hide.Hide, "_e_region", e_region)
    monkeypatch.setattr(gather_hide.Hide, "drain_for", drain_for)
    monkeypatch.setattr(profiler, "signpost", signpost)
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    try:
        for c in cells:
            case, h = c.rsplit("_p", 1)
            cell = SJ.PackedCell(runtime, kv, mesh_device, layers, case, int(h), text)
            with packed("on"), _pc.switch("PACKED_GLUED", "on"):
                for _ in range(2):
                    cell.run(True)
                    cell.run(False)
                cell.run(True)
                gather_engine.HOST_S.clear()
                tr.ev.clear()

                def on_layer(i, hh):
                    if tr.on:
                        tr.ev.append(("layer", i))

                import ttnn
                from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
                from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

                n, lens = len(cell.lens), cell.lens
                segs, ids, sts = [], [], []
                for k in range(n):
                    s = cell.h
                    segs.append(Segment(k, s, s + lens[k], None))
                    ids.append(cell.text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                    sts.append(cell.states[k])
                desc = cell.make(segs)
                inp = PD.make_input(mesh_device, desc, ids)
                model.sync()
                with tr:
                    tr.on = True
                    tr.ev.append(("layer", "pre"))
                    try:
                        nat = PD.ids_from_input(mesh_device, inp, desc)
                        PD.run_chunk(model, desc, nat, sts, layers, last=False, on_layer=on_layer, inp=inp)
                        model.sync()
                    finally:
                        tr.on = False
                ttnn.deallocate(inp)
                host = {k: (round(v[0] * 1e3, 3), v[1]) for k, v in gather_engine.HOST_S.items()}
                print(f"GR1 MAP {c}: engine host ms (calls) {host}\n{_summary(tr.ev[1:])}", flush=True)
                if os.environ.get("GR1_RAW", "") == "1":  # (diagnostic: the raw events, ops by name and site)
                    for e in tr.ev:
                        print("GR1 RAW", e, flush=True)
                ops_total = Counter(e[1] for e in tr.ev if e[0] == "op")
                print(f"GR1 MAP {c}: ops a chunk {sum(ops_total.values())}", flush=True)
    finally:
        SJ._free_kv(runtime, kv)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
