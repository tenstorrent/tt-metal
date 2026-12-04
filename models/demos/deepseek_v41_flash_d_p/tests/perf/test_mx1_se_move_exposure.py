# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MX.1 (OWNER 2026-12-04, PK.1 fix 1), measurement half: how much of the free-order shared expert's owner move (the
TP all_to_all_async_generic in tt/moe_block_v2_adapter._own_rows, se [S/SP, H/TP] -> [S/(SP TP), H]) is exposed on the
device, per packing, history and kind, and the data movement it does per chip.

One load (the serving runtime's slots, as test_pk1_single_vs_packed), at each MX1_POS history, each kind (steady:
write_start = start; resumed: start + 128) and each MX1_CASES packing, two sides:
    base   MOE_SHARED_OWNER_MOVE=all_to_all (the path before MX.1)
    fused  MOE_SHARED_OWNER_MOVE=fused (moe_tail's owner-rows tail)
    skip   TIMING ONLY: the se all_to_all replaced by a persistent zero [1, 1, S/(SP TP), H] tensor (no device program;
           the layer output lacks the shared expert, sane data so the routing's timing is the real one's): the device
           time the move costs on the chunk's critical path
Each side: MX1_WALLS clean walls (median), MX1_RUNS real-time profiled runs. Per profiled run: the slowest chip's
summed program time, the critical chip's span, and per MoE layer per chip the se all_to_all's [start, end] and the
MoE block's ops (moe_head .. add) from the real-time records. Exposure per layer: the all_to_all on the TP row's
last-arriving chip (min over the row's chips of its duration: what the move itself takes once every chip is in),
max over rows; the rest of a chip's duration is waiting for its row peers (skew the next collective would absorb).
The changed ops (base: the all_to_all, to_layout, add; fused: moe_tail) the same way, per layer.
Writes MX1_OUT (json); the tables are in results/MX.1_report.md.

    BRINGUP_CHUNK=8192 <the gate's packed switches> MX1_POS=51200,1024000 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_mx1_se_move_exposure.py
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import statistics
import sys
from collections import defaultdict

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing import batch, profiler
from models.demos.common.bringup.testing.harness import spec
from models.demos.common.bringup.testing.profile import PositionGolden
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)
CHUNK, packed = _pc.CHUNK, _pc.packed

S = spec()
BATCH_SHARED = True
BATCH_ITEM_VARS = ("MX1_POS", "MX1_CASES", "MX1_KINDS", "MX1_RUNS", "MX1_WALLS", "MX1_OUT", "MX1_SIDES")
BATCH_POS_VARS = ("MX1_POS",)
BATCH_LAYERS = "executed"
SHIFT = 4096
REPLAY = 128


def _env_list(name, default):
    v = os.environ.get(name, "").strip()
    return [x.strip() for x in v.split(",") if x.strip()] if v else default


class _Tap:
    """Wraps the adapter's se all_to_all (caller _own_rows, in_dim 3 -> out_dim 2) and _own_rows itself: the device
    operation id ranges of each, per layer; ``skip`` makes the all_to_all a host-only allocation (timing only)."""

    def __init__(self, ttnn, adapter_mod):
        self.ttnn, self.mod = ttnn, adapter_mod
        self.skip = False
        self.zeros = {}  # (skip: one zero tensor a spec, made outside the timed runs, never freed by the adapter)
        self.rec = None
        self.orig_dealloc = adapter_mod.dealloc
        self.orig_tail = ttnn.bringup.ds41.moe_block.moe_tail  # list of {"layer", "a2a": (i0, i1), "moe": (i0, i1)}
        self.orig_a2a = ttnn.experimental.all_to_all_async_generic
        self.orig_own = adapter_mod.TtMoEBlockV2Layer._own_rows
        tap = self

        def a2a(x, *a, **k):
            caller = sys._getframe(1).f_code.co_name
            if caller != "_own_rows" or k.get("in_dim") != 3 or k.get("out_dim") != 2:
                return tap.orig_a2a(x, *a, **k)
            if tap.skip:  # (a persistent zero tensor of the move's output spec: the layer's data stays sane - an
                # unwritten buffer's garbage changes the routing downstream, so the MoE's own time)
                sh = list(x.shape)
                tp = tuple(x.device().shape)[1]
                out = (sh[0], sh[1], sh[2] // tp, sh[3] * tp)
                z = tap.zeros.get(out)
                if z is None:
                    import torch

                    z = tap.zeros[out] = tap.ttnn.from_torch(
                        torch.zeros(out, dtype=torch.bfloat16),
                        dtype=x.dtype,
                        layout=x.layout,
                        device=x.device(),
                        memory_config=tap.ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=tap.ttnn.ReplicateTensorToMesh(x.device()),
                    )
                return z
            i0 = tap.ttnn._ttnn.get_device_operation_id()
            out = tap.orig_a2a(x, *a, **k)
            if tap.rec is not None and tap.rec:
                tap.rec[-1]["a2a"] = (i0, tap.ttnn._ttnn.get_device_operation_id())
                tap.rec[-1]["changed"] = i0
            return out

        def moe_tail(*a, **k):
            if tap.rec is not None and tap.rec:
                tap.rec[-1]["changed"] = tap.ttnn._ttnn.get_device_operation_id()
            return tap.orig_tail(*a, **k)

        def own(self_, *a, **k):
            if tap.rec is not None:
                tap.rec.append({"layer": profiler._P.get("layer") if profiler._P else None})
            i0 = tap.ttnn._ttnn.get_device_operation_id()
            out = tap.orig_own(self_, *a, **k)
            if tap.rec is not None:
                tap.rec[-1]["moe"] = (i0, tap.ttnn._ttnn.get_device_operation_id())
            return out

        def dealloc(t, *a, **k):
            if any(t is z for z in tap.zeros.values()):
                return None
            return tap.orig_dealloc(t, *a, **k)

        self.a2a, self.own, self.dealloc, self.moe_tail = a2a, own, dealloc, moe_tail

    def install(self, monkeypatch):
        monkeypatch.setattr(self.ttnn.experimental, "all_to_all_async_generic", self.a2a)
        monkeypatch.setattr(self.mod.TtMoEBlockV2Layer, "_own_rows", self.own)
        monkeypatch.setattr(self.mod, "dealloc", self.dealloc)
        monkeypatch.setattr(self.ttnn.bringup.ds41.moe_block, "moe_tail", self.moe_tail)


def _stamps(pr: dict, rec: list, shape) -> dict:
    """Per MoE layer, per chip: the se all_to_all's start / end / duration and the MoE block's program times; the
    exposure figures (module docstring)."""
    recs = pr["rt_records"]
    chip_of = pr["dev_to_chip"]
    to_chip = lambda d: chip_of.get(int(d), int(d))  # noqa: E731
    sp, tp = shape
    out = {"layers": [], "a2a_slowest_sum_ms": 0.0, "a2a_exposed_ms": 0.0, "a2a_median_chip_ms": 0.0}
    per_chip_sum = defaultdict(float)
    out["changed_slowest_sum_ms"] = out["changed_exposed_ms"] = 0.0
    changed_chip = defaultdict(float)
    for r in rec:
        if "changed" in r and "moe" in r:  # (the changed ops: a2a + to_layout + add, or the fused moe_tail)
            st, en, tot = {}, {}, defaultdict(float)
            for i in range(r["changed"], r["moe"][1]):
                for d, e in (recs.get(i) or {}).items():
                    c = to_chip(d)
                    st[c] = min(st.get(c, e[1]), e[1])
                    en[c] = max(en.get(c, e[2]), e[2])
                    tot[c] += e[0]
            if tot:
                for c, v in tot.items():
                    changed_chip[c] += v
                rows = defaultdict(list)
                for c in st:
                    rows[c // tp].append(en[c] - st[c])
                out["changed_slowest_sum_ms"] += max(tot.values()) / 1e6
                out["changed_exposed_ms"] += max(min(v) for v in rows.values()) / 1e6
    if changed_chip:
        out["changed_median_chip_ms"] = round(statistics.median(changed_chip.values()) / 1e6, 3)
    out["changed_slowest_sum_ms"] = round(out["changed_slowest_sum_ms"], 3)
    out["changed_exposed_ms"] = round(out["changed_exposed_ms"], 3)
    for r in rec:
        if "a2a" not in r or "moe" not in r:
            continue
        a, b = r["a2a"]
        st, en = {}, {}
        for i in range(a, b):
            for d, e in (recs.get(i) or {}).items():
                c = to_chip(d)
                st[c] = min(st.get(c, e[1]), e[1])
                en[c] = max(en.get(c, e[2]), e[2])
        if not st:
            continue
        dur = {c: en[c] - st[c] for c in st}
        for c, v in dur.items():
            per_chip_sum[c] += v
        rows = defaultdict(list)
        for c, v in dur.items():
            rows[c // tp].append(v)
        exposed = max(min(v) for v in rows.values())  # (the last-arriving chip of each TP row; the worst row)
        # the MoE block's programs per chip (moe_head .. add), summed
        m0, m1 = r["moe"]
        moe = defaultdict(float)
        for i in range(m0, m1):
            for d, e in (recs.get(i) or {}).items():
                moe[to_chip(d)] += e[0]
        out["layers"].append(
            {
                "layer": r.get("layer"),
                "a2a_us": {str(c): round(v / 1e3, 1) for c, v in sorted(dur.items())},
                "exposed_us": round(exposed / 1e3, 1),
                "moe_us_max": round(max(moe.values()) / 1e3, 1) if moe else 0.0,
            }
        )
        out["a2a_slowest_sum_ms"] += max(dur.values()) / 1e6
        out["a2a_exposed_ms"] += exposed / 1e6
    if per_chip_sum:
        out["a2a_median_chip_ms"] = statistics.median(per_chip_sum.values()) / 1e6
        out["a2a_chip_sum_ms"] = {str(c): round(v / 1e6, 3) for c, v in sorted(per_chip_sum.items())}
    for k in ("a2a_slowest_sum_ms", "a2a_exposed_ms", "a2a_median_chip_ms"):
        out[k] = round(out[k], 3)
    return out


def _device(pr: dict) -> tuple[float, float]:
    """(slowest chip's summed program ms, critical chip's span ms)."""
    chip_of = pr["dev_to_chip"]
    tot, lo, hi = defaultdict(float), {}, {}
    for chips in pr["rt_records"].values():
        for d, e in chips.items():
            c = chip_of.get(int(d), int(d))
            tot[c] += e[0]
            lo[c] = min(lo.get(c, e[1]), e[1])
            hi[c] = max(hi.get(c, e[2]), e[2])
    span = max(hi[c] - lo[c] for c in hi) if hi else 0.0
    return round(max(tot.values()) / 1e6, 3), round(span / 1e6, 3)


@pytest.mark.timeout(7200)
def test_mx1_se_move_exposure(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn
    from models.demos.deepseek_v41_flash_d_p.tests import test_skip_positions as SP
    from models.demos.deepseek_v41_flash_d_p.tests.packed import ladder_common as L
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_packed_walls as W
    from models.demos.deepseek_v41_flash_d_p.tt import moe_block_v2_adapter as MBA
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, GluedChunk, Segment

    L = importlib.reload(L)
    assert int(S.data["target"]["chunk"]) == CHUNK
    full = list(S.layers())
    layers = batch.run_layers(S, full, last_chunk=False)
    cases = _env_list("MX1_CASES", ["1x8k", "4x2k", "4x1792s", "8x1k"])
    kinds = _env_list("MX1_KINDS", ["steady", "resumed"])
    pos = [int(x) for x in _env_list("MX1_POS", ["51200", "1024000"])]
    sides = _env_list("MX1_SIDES", ["base", "fused", "skip"])
    runs = int(os.environ.get("MX1_RUNS", "3"))
    walls_n = int(os.environ.get("MX1_WALLS", "5"))
    deploy = int(S.get("deploy.seq") or S.get("target.seq"))
    cap = W._cap(deploy)
    want = max(cap, int(S.data["target"]["seq"]))
    monkeypatch.setitem(S.data["target"], "seq", want)
    nmax = max([len(L.CASES[c]) for c in cases] + [1])
    monkeypatch.setenv("WALLS_FRESH_SLOTS", str(nmax))
    runtime, adapter, hf, params = SP._runtime(mesh_device, layers, CHUNK, want)
    model = runtime.model
    loaded = model.skip_mode
    if loaded != "decode":
        model.use_decoder_skip("decode")
    orig_layer = model.layer

    def tagged_layer(i, *a, **k):
        profiler.set_layer(i)
        try:
            return orig_layer(i, *a, **k)
        finally:
            profiler.set_layer(None)

    monkeypatch.setattr(model, "layer", tagged_layer)
    tap = _Tap(ttnn, MBA)
    tap.install(monkeypatch)
    text = PositionGolden(S, (nmax - 1) * SHIFT + max(pos) + 2048 + CHUNK, CHUNK).tokens()
    kv = adapter.allocate_kv_cache(mesh_device=mesh_device, hf_config=hf, params=params)
    mesh = mesh_device
    shape = tuple(mesh.shape)
    report = {"meta": {"layers": list(layers), "chunk": CHUNK, "cap": want, "runs": runs, "walls": walls_n}}
    for case in cases:  # (the data movement: which chips hold which segment; the move is the same for every packing)
        lens = L.CASES[case]
        q, chips = 0, []
        per = CHUNK // (shape[0] * shape[1])
        for n in lens:
            k = -(-n // per)
            chips.append(list(range(q, q + k)))
            q += k
        report["meta"][f"chips|{case}"] = chips
    out = os.environ.get("MX1_OUT", "").strip() or f"/scratch/{os.environ.get('USER', 'x')}/mx1/exposure.json"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    it = [0]

    def dump():
        with open(out, "w") as f:
            json.dump(report, f)

    try:
        for h in pos:
            for case in cases:
                lens = L.CASES[case]
                n = len(lens)
                states = [runtime.state(kv, k) for k in range(n)]
                make = (
                    (lambda segs: ChunkDescriptor.packed(CHUNK, segs))
                    if case == "4x2k"
                    else (lambda segs: GluedChunk(CHUNK, tuple(segs)))
                )
                for kind in kinds:
                    ws = kind == "resumed"

                    def run(prev, prof=False, lens=lens, n=n, states=states, make=make, ws=ws):
                        order = [(k + it[0]) % n for k in range(n)]
                        segs, ids, sts = [], [], []
                        for k in order:
                            s = h - (lens[k] if prev else 0)
                            w = s + REPLAY if (ws and not prev) else None
                            segs.append(Segment(k, s, s + lens[k], w))
                            ids.append(text[k * SHIFT + s : k * SHIFT + s + lens[k]].long())
                            sts.append(states[k])
                        desc = make(segs)
                        inp = PD.make_input(mesh, desc, ids)
                        model.sync()
                        if prof:
                            tap.rec = []
                            profiler.enable(mesh, rt=True, calls=True)
                            profiler.set_layer(None)
                            profiler.signpost("chunk_input")
                        res = None
                        try:
                            import time

                            t0 = time.time()
                            nat = PD.ids_from_input(mesh, inp, desc)
                            PD.run_chunk(model, desc, nat, sts, layers, last=False, inp=inp)
                            model.sync()
                            wall = (time.time() - t0) * 1e3
                            if prof:
                                profiler.signpost("end")
                                profiler.finish_rt()
                                res = profiler.result()
                        finally:
                            if prof:
                                profiler.disable()
                            ttnn.deallocate(inp)
                        rec, tap.rec = tap.rec, None
                        return wall, res, rec

                    for side in sides:
                        tap.skip = side == "skip"
                        with contextlib.ExitStack() as es:
                            es.enter_context(packed("on"))
                            es.enter_context(_pc.switch("PACKED_GLUED", "on"))
                            es.enter_context(
                                _pc.switch("MOE_SHARED_OWNER_MOVE", "fused" if side == "fused" else "all_to_all")
                            )

                            def one_run():
                                run(True)
                                w, _, _ = run(False)
                                it[0] += 1
                                return round(w, 1)

                            t = L.time_kind(mesh, one_run, runs=walls_n) if walls_n else {"wall": None, "spread": None}
                            digs = []
                            for _ in range(runs):
                                run(True)
                                _, pr, rec = run(False, prof=True)
                                it[0] += 1
                                dev, span = _device(pr)
                                st = _stamps(pr, rec, shape)
                                digs.append({"device_ms": dev, "span_ms": span, **st})
                                del pr
                        tap.skip = False
                        key = f"{case}|{kind}|{h}|{side}"
                        dmed = statistics.median(d["device_ms"] for d in digs)
                        smed = statistics.median(d["span_ms"] for d in digs)
                        emed = statistics.median(d["a2a_exposed_ms"] for d in digs)
                        amed = statistics.median(d["a2a_slowest_sum_ms"] for d in digs)
                        cmed = statistics.median(d["changed_slowest_sum_ms"] for d in digs)
                        cexp = statistics.median(d["changed_exposed_ms"] for d in digs)
                        cchip = statistics.median(d.get("changed_median_chip_ms", 0.0) for d in digs)
                        report[key] = {
                            "changed_slowest_sum": cmed,
                            "changed_exposed": cexp,
                            "changed_median_chip": cchip,
                            "wall": t["wall"],
                            "spread": t["spread"],
                            "device": dmed,
                            "span": smed,
                            "a2a_exposed": emed,
                            "a2a_slowest_sum": amed,
                            "runs": digs,
                        }
                        print(
                            f"MX1 {case} {kind} p{h} {side}: wall {t['wall']} (spread {t['spread']}), device {dmed:.2f} "
                            f"span {smed:.2f} (runs {[d['device_ms'] for d in digs]}), a2a slowest-sum {amed:.3f} "
                            f"exposed {emed:.3f} median-chip {statistics.median(d['a2a_median_chip_ms'] for d in digs):.3f}; "
                            f"changed ops slowest-sum {cmed:.3f} exposed {cexp:.3f} median-chip {cchip:.3f}",
                            flush=True,
                        )
                        dump()
    finally:
        for key in [k for k in runtime._states if k[0] == id(kv)]:
            try:
                runtime._states.pop(key).free()
            except Exception as e:  # noqa: BLE001
                print(f"state free: {e}")
        for tt in kv.contract.by_config.values():
            if tt.is_allocated():
                ttnn.deallocate(tt)
        if loaded != "decode":
            model.use_decoder_skip(loaded)
        dump()
    print(f"MX1 report -> {out}", flush=True)
    metrics.record("mx1_exposure_out", out)
