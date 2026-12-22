# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HT.2 (OWNER 2026-12-22): PROMPT ISOLATION OF A PACKED CHUNK WITH A SEGMENT ENDING INSIDE IT, through Hide.tails
(tt/gather_hide.py) on the SHIPPED settings, in its two live variants:

    noeng  the basic plan (no gather engine): Hide.tails' OWNED branch, history_gather.owned_tails_prepare /
           owned_tails_send build and send every segment's tail plan
    eng    the gather engine forced on (GATHER_ENGINE_ALWAYS=on, call-time, the same load): Hide._e_tails, the tails
           as the engine table's out-of-band pieces (owned_tails_prepare checked against the table's tents)

Hide.tails' non-owned loop is gone (HT.2, DS41-616: dead on HEAD, a raise now). Settings: the gate's (4-bit history
HISTORY_FORMAT=bfp4, COMPRESSOR_FUSED=on, COMPRESS_KV_SERVED as shipped, every packed switch as the gate sets them);
the test only switches GATHER_ENGINE_ALWAYS for the eng variant, and asserts the shipped history format.

The case (the smallest history that builds a tail plan with a trimmed end: a tail needs a segment start >= chunk;
results/HT.1_report.md):

    chunk 0  J[0, 8192)                                         one segment
    chunk 1  J[8192, 14336)                                     one segment
    chunk 2  J[14336, 16384) | K[0, 2048) | L[0, 2048) | M[0, 2048)    the case (32 chips, 8 each)

J's segment starts mid-period (14336 % 8192 = 6144) and ends inside the chunk (16384 < 14336 + 8192): its tail covers
history_gather.chunk_periods(14336, 8192, run_end) = 2 periods, one fewer than start + chunk's 3 (``trimmed``). The
longest history is 14336 (far below GATHER_ENGINE_MIN_HIST, one segment with a history: no count rule), so without
the force the chunk takes the basic plan.

Checks, per variant (bit-exact, tests/packed/isolation_common.py's contract): every chunk of the packed world (slots
0-3, which runtime.compile left junk in; J K L M in slots 0 1 2 3 for noeng, rotated to 3 0 1 2 for eng, so eng's
slots never hold noeng's identical bytes) against the same request ALONE (one-segment chunks at the same boundaries,
in slots nothing else uses: noeng 6-9, eng 10-13, each variant its own alone world under its own setting): outputs of
the captured computed layers, every served record [0, cap(end)) of the slot (window / snapshot, compressed KV, index
keys, every layer), the engram tails and the slot's id history, and the acks; bystanders (slots 4 and 5: warm-up
junk, never in a chunk; slot 14: never used) byte-identical (whole slabs), digested once at each variant boundary.
Leftovers: every owned history buffer (one a source, shared by every slot: the alone J's case chunk leaves J's tail
rows there) is filled with POISON before EVERY case-chunk call, alone and packed, so a chunk passes only if its own
prefetch and tail send wrote what it reads. Determinism: the packed world run twice on the same load (the same slots,
the second over the first's leftovers), every byte of the second equal to the first's. Reach (recorded, in the case
chunk of the packed world, both runs): <v>_owned_calls (Hide.tails calls that took the owned branch),
<v>_engine_calls (calls that took the engine's tails), <v>_trimmed (owned_tails_prepare entries whose period count
the segment's run_end cut), <v>_tail_sends / <v>_tail_rows_sent (owned_tails_send calls and rows: the basic plan's
actual sends), <v>_engine_tail_launches (gather_engine.Engine.region launches carrying the tails piece: the engine's
actual sends, not _e_tails' early return).

    DS41_SERVING_LOAD=full BRINGUP_CHUNK=8192 DS41_PACKED=on ... DS41_ENGRAM_TABLE=resident DS41_DECODER_SKIP=decode \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_tails_isolation.py
"""

from __future__ import annotations

import importlib
import sys
import time
from contextlib import nullcontext

import pytest

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.packed import isolation_common as _ic
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc


def _fresh(mod):
    """The helper module as this file sees it now (the resident runner keeps helper modules of an earlier request;
    test_packed_fast_tier's FIX.46 pattern)."""
    if sys.modules.get(mod.__name__) is mod:
        return importlib.reload(mod)
    return importlib.import_module(mod.__name__)


_ic = _fresh(_ic)
_pc = _fresh(_pc)

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True  # (the gate's full load, shared with HR.1's units: every layer, DS41_SERVING_LOAD=full)
ISOLATION_TEST = True  # F339: reaches tt/gather_hide.Hide.tails (owned branch and the engine's tails)
CHUNK = 8192
MAX_SEQ = 147456  # (runtime.compile's warm-up kinds need it: test_packed_fast_tier's MAX_SEQ)
BATCH_MAX_SEQ = 147456
SLOTS = 15  # packed 0-3 (warm-up junk), bystanders 4-5 (warm-up junk) and 14 (never used), alone 6-9 / 10-13
BYSTANDERS = (4, 5, 14)
VARIANTS = ("noeng", "eng")
REQS = {  # name: (text offset, packed slot per variant (eng rotated: not noeng's bytes), alone slot per variant)
    "J": (0, {"noeng": 0, "eng": 3}, {"noeng": 6, "eng": 10}),
    "K": (20000, {"noeng": 1, "eng": 0}, {"noeng": 7, "eng": 11}),
    "L": (26000, {"noeng": 2, "eng": 1}, {"noeng": 8, "eng": 12}),
    "M": (32000, {"noeng": 3, "eng": 2}, {"noeng": 9, "eng": 13}),
}
POISON = 0x77  # (a fixed non-zero byte: every owned history buffer is filled with it before each case-chunk call)
CHUNKS = [  # (request, start, end, write_start); the last is the case
    [("J", 0, 8192, None)],
    [("J", 8192, 14336, None)],
    [("J", 14336, 16384, None), ("K", 0, 2048, None), ("L", 0, 2048, None), ("M", 0, 2048, None)],
]
CASE = len(CHUNKS) - 1


class Reach:
    """While installed: Hide.tails' calls at a gathered source's own layer by branch (``owned``: the basic plan's
    owned group; ``engine``: the gather engine's tails; ``other``: neither, the removed loop's raise), the chunks' plan
    modes, and owned_tails_prepare's entries whose period count the segment's end cut (``trimmed``) or whose end is
    before start + chunk (``ends``). Counted while ``case`` is set (the packed world's case chunk); ``all_*`` always."""

    def __init__(self):
        self.case = False
        keys = ("owned", "engine", "other", "trimmed", "ends", "prepares", "basic", "engmode", "sends", "rows", "oob")
        self.n = {k: 0 for k in keys}
        self.all = {k: 0 for k in ("owned", "engine", "other", "trimmed")}

    def _add(self, k, v=1):
        if k in self.all:
            self.all[k] += v
        if self.case:
            self.n[k] += v

    def __enter__(self):
        gh = importlib.import_module("models.demos.deepseek_v41_flash_d_p.tt.gather_hide")
        cls = gh.Hide
        hg = cls.tails.__globals__["history_gather"]  # (DS41-380: the module the held class reads)
        ge = cls.tails.__globals__["gather_engine"]
        tails0, prep0, init0 = cls.tails, hg.owned_tails_prepare, cls.__init__
        send0, region0 = hg.owned_tails_send, ge.Engine.region
        per = hg.chunk_periods
        me = self

        def tails(self, block, steps):
            s, i = block.kv_src, block.layer
            if s == i and s in self.sources:
                if self.eng is not None:
                    me._add("engine")
                elif self.groups.get(s) is not None:
                    me._add("owned")
                else:
                    me._add("other")
            return tails0(self, block, steps)

        def prep(group, chunk, locs):
            me._add("prepares")
            for st, en in zip(group.starts, group.ends):
                if per(st, chunk, en) < per(st, chunk):
                    me._add("trimmed")
                if en is not None and int(en) < int(st) + int(chunk):
                    me._add("ends")
            return prep0(group, chunk, locs)

        def send(plan, sub=None):  # (the basic plan's actual tail send: one program, rows [h, local rows))
            me._add("sends")
            me._add("rows", sum(max(0, int(lr) - int(h)) for _, _, h, lr, _ in plan[2]))
            return send0(plan, sub)

        def region(self, ready, oob=None, look=False, dyn=False):  # (the engine's launch carrying the tails piece)
            if oob is not None:
                me._add("oob")
            return region0(self, ready, oob, look=look, dyn=dyn)

        def init(self, *a, **k):
            init0(self, *a, **k)
            me._add("basic" if self.mode == "basic" else "engmode")

        cls.tails, hg.owned_tails_prepare, cls.__init__ = tails, prep, init
        hg.owned_tails_send, ge.Engine.region = send, region
        self.undo = (cls, hg, ge, tails0, prep0, init0, send0, region0)
        self.hg = hg
        return self

    def __exit__(self, *exc):
        cls, hg, ge, tails0, prep0, init0, send0, region0 = self.undo
        cls.tails, hg.owned_tails_prepare, cls.__init__ = tails0, prep0, init0
        hg.owned_tails_send, ge.Engine.region = send0, region0
        return False


class Poison:
    """Every owned history buffer of the mesh (history_gather._BUF: a gathered source's record buffer, shared by every
    slot) filled with POISON on the device (page_copy from one junk tensor a shape), so a case chunk reads only what
    its own prefetch and tail send wrote there, never an earlier call's leftovers (the alone J's tail rows)."""

    def __init__(self, mesh, hg):
        self.mesh, self.hg, self.junk, self.n, self.bufs = mesh, hg, {}, 0, 0

    def __call__(self) -> None:
        import torch

        import ttnn
        from models.demos.deepseek_v41_flash_d_p.tt.page_copy import page_copy

        hit = self.hg._BUF.get(id(self.mesh))
        bufs = [b for b in (hit[1].values() if hit else ()) if b.hist_owners is not None and b.bfp4]
        assert bufs, "no owned history buffer to poison"
        for b in bufs:
            shape = (1, 1, int(b.alloc_rows), int(b.width))
            j = self.junk.get(shape)
            if j is None:
                j = self.junk[shape] = ttnn.from_torch(
                    torch.full(shape, POISON, dtype=torch.uint8),
                    dtype=ttnn.uint8,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=self.mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
            page_copy(j, b.tensor, 0, 0, int(b.alloc_rows))
        ttnn.synchronize_device(self.mesh)
        self.n += 1
        self.bufs = len(bufs)


def _served(bench, seg) -> dict:
    """Bench.served after the engram chain (DS41-513: the tails and id history are the chain's), with the slot's id
    history [0, cap) (as test_served_isolation.Served.served)."""
    from models.demos.deepseek_v41_flash_d_p.tt.attention import prefill_end

    bench.model.wait_engram()
    out = bench.served(seg)
    st = bench.runtime.state(bench.kv, int(seg.slot))
    cap = int(prefill_end(int(seg.end)))
    if st.history is not None and cap > 0:
        out[(-1, "id_history")] = _ic.digest(st.history[:cap].clone())
    return out


def _run_chunk(bench, text, chunk, slots: list) -> list:
    from models.demos.deepseek_v41_flash_d_p.tt.packed import Segment

    segs = [Segment(sl, s, e, ws) for sl, (n, s, e, ws) in zip(slots, chunk)]
    ids = [text[REQS[n][0] + s : REQS[n][0] + e] for n, s, e, _ in chunk]
    recs, _ = bench.run(segs, ids, capture=bench.capture_layers)
    for seg, rec in zip(segs, recs):
        rec.served = _served(bench, seg)
    return recs


def _same(v, tag, got, want, slot_want, slot_got) -> None:
    v.compare(tag, got, want, slot_want, slot_got)
    bad = {i: got.smp[i] for i in got.out if got.out.get(i) != want.out.get(i)}
    if bad or set(got.out) != set(want.out):
        v.out_diff_of(bad, want)


def _variant(bench, text, name: str, reach: Reach, poison: Poison) -> dict:
    """One variant: its alone world, then the packed world twice -> verdicts and counts. Every case-chunk call (alone
    and packed) runs over owned history buffers full of POISON."""
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine

    out = {"alone": _ic.Verdict(), "repeat": _ic.Verdict()}
    sw = _pc.switch("GATHER_ENGINE_ALWAYS", "on") if name == "eng" else nullcontext()
    b0 = bench.builds
    n0 = dict(reach.n)
    t0 = time.time()
    with sw:
        assert gather_engine.always() == (name == "eng"), (name, gather_engine.always())
        ref = []  # the alone world: J's chunks alone, then each request of the case alone
        for ci, chunk in enumerate(CHUNKS):
            row = []
            for x in chunk:
                if ci == CASE:
                    poison()
                row.append(_run_chunk(bench, text, [x], [REQS[x[0]][2][name]])[0])
            ref.append(row)
        _ic.live_check({(n, 0): r for (n, *_), r in zip(CHUNKS[CASE], ref[CASE])}, ("K", 0), ("L", 0))
        runs = []
        for rep in range(2):  # the packed world, twice (determinism)
            recs = []
            for ci, chunk in enumerate(CHUNKS):
                if ci == CASE:
                    poison()
                reach.case = ci == CASE
                try:
                    recs.append(_run_chunk(bench, text, chunk, [REQS[n][1][name] for n, *_ in chunk]))
                finally:
                    reach.case = False
                for (n, s, e, _), got, want in zip(chunk, recs[-1], ref[ci]):
                    tag = f"[{name}] run {rep} chunk {ci} {n}[{s},{e}) slot {REQS[n][1][name]}"
                    _same(out["alone"], tag + " vs alone", got, want, REQS[n][2][name], REQS[n][1][name])
            runs.append(recs)
        for ci, chunk in enumerate(CHUNKS):
            for (n, s, e, _), got, want in zip(chunk, runs[1][ci], runs[0][ci]):
                sl = REQS[n][1][name]
                _same(out["repeat"], f"[{name}] repeat chunk {ci} {n}[{s},{e})", got, want, sl, sl)
    out["n"] = {k: reach.n[k] - n0[k] for k in reach.n}
    out["builds"] = bench.builds - b0
    out["s"] = time.time() - t0
    return out


@mesh_parametrize(timeout_s=1800)
def test_tails_isolation(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.common.bringup.testing import batch
    from models.demos.deepseek_v41_flash_d_p.tt import gather_engine
    from models.demos.deepseek_v41_flash_d_p.tt import history_gather as HG
    from models.demos.deepseek_v41_flash_d_p.tt import packed_device as PD
    from models.demos.deepseek_v41_flash_d_p.tt.compressor import compressor_fused
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    t_start = time.time()
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192 (the gate's packed load)"
    for k in ("PACKED", "PACKED_GLUED", "PACKED_GLUED_ONECALL", "PACKED_GLUED_DYNAMIC", "POS_DYNAMIC"):
        assert settings.get(k) == "on", f"{k}={settings.get(k)}: the shipped packed path needs it on"
    for k in ("PACKED_GATHER_HIDE", "PACKED_ATTN_ONECALL", "HISTORY_GATHER_HIDE"):
        assert settings.get(k) == "on", f"{k}={settings.get(k)}: Hide.tails runs only with it on"
    assert settings.get("DECODER_SKIP") == "decode", "run with DS41_DECODER_SKIP=decode"
    # the shipped history format (owner: never a bf16 history here) and the fused compressor
    assert HG.bfp4_on() and HG.owned_on(), "HISTORY_FORMAT=bfp4 (the shipped 4-bit history)"
    assert compressor_fused(), "COMPRESSOR_FUSED=on (shipped)"
    assert gather_engine.on(), "PACKED_GATHER_ENGINE=on (shipped: the eng variant forces it at this history)"
    assert not gather_engine.always(), "GATHER_ENGINE_ALWAYS must be off outside the eng variant (shipped)"
    text = Golden.for_rung(S, "s56320").tokens().reshape(-1).long()
    loads0 = int(batch._LOADS["n"])
    fb0 = int(PD.STATS["fallback"])
    res = {}
    bench = _ic.Bench(mesh_device, S, MAX_SEQ, SLOTS)
    loads = int(batch._LOADS["n"]) - loads0
    try:
        bench.hold(range(SLOTS))
        # bystander digests once at each variant boundary: before noeng, between, after eng
        marks = [{s: bench.slab_digest(s) for s in BYSTANDERS}]
        with Reach() as reach:
            poison = Poison(mesh_device, reach.hg)
            for name in VARIANTS:
                res[name] = _variant(bench, text, name, reach, poison)
                marks.append({s: bench.slab_digest(s) for s in BYSTANDERS})
        for k, name in enumerate(VARIANTS):
            for s in BYSTANDERS:
                res[name]["alone"].bystander(f"[{name}] bystander slot {s}", marks[k][s], marks[k + 1][s])
        canary = _ic.Verdict()
        canary.bystander("canary (whole test)", marks[0][BYSTANDERS[-1]], marks[-1][BYSTANDERS[-1]])
    finally:
        bench.close()
    wall = time.time() - t_start
    fallback = int(PD.STATS["fallback"]) - fb0
    for name in VARIANTS:
        r = res[name]
        va, vr, n = r["alone"], r["repeat"], r["n"]
        p = f"tails_{name}"
        metrics.record(f"{p}_owned_calls", int(n["owned"]))
        metrics.record(f"{p}_engine_calls", int(n["engine"]))
        metrics.record(f"{p}_other_calls", int(n["other"]))
        metrics.record(f"{p}_trimmed", int(n["trimmed"]))
        metrics.record(f"{p}_end_inside", int(n["ends"]))
        metrics.record(f"{p}_tail_sends", int(n["sends"]))
        metrics.record(f"{p}_tail_rows_sent", int(n["rows"]))
        metrics.record(f"{p}_engine_tail_launches", int(n["oob"]))
        metrics.record(f"{p}_tails_prepares", int(n["prepares"]))
        metrics.record(f"{p}_basic_chunks", int(n["basic"]))
        metrics.record(f"{p}_engine_chunks", int(n["engmode"]))
        metrics.record(f"{p}_mismatches", int(va.out_mm + va.served_mm + va.ack_mm + va.bystander_mm))
        metrics.record(f"{p}_output_mismatches", int(va.out_mm))
        metrics.record(f"{p}_served_mismatches", int(va.served_mm))
        metrics.record(f"{p}_ack_mismatches", int(va.ack_mm))
        metrics.record(f"{p}_bystander_mismatches", int(va.bystander_mm))
        metrics.record(f"{p}_repeat_mismatches", int(vr.out_mm + vr.served_mm + vr.ack_mm))
        metrics.record(f"{p}_output_max_abs_diff", float(max(va.out_diff, vr.out_diff)))
        metrics.record(f"{p}_segments", int(va.segments))
        metrics.record(f"{p}_program_builds", int(r["builds"]))  # (recorded, not gated: the eng variant forces)
        metrics.record(f"{p}_s", round(r["s"], 1))
        print(
            f"TAILS-ISO [{name}]: case chunk (2 runs): Hide.tails owned {n['owned']} / engine {n['engine']} / other "
            f"{n['other']}; sends: owned_tails_send {n['sends']} ({n['rows']} rows), engine tail launches {n['oob']}; "
            f"owned_tails_prepare {n['prepares']} calls, {n['trimmed']} entries trimmed to the segment "
            f"end ({n['ends']} ends inside the chunk); plans basic {n['basic']} / engine {n['engmode']}; vs alone: "
            f"{va.segments} segments, outputs {va.out_mm}, served {va.served_mm}, acks {va.ack_mm}, bystanders "
            f"{va.bystander_mm} (max |diff| {va.out_diff}); repeat: outputs {vr.out_mm}, served {vr.served_mm}, acks "
            f"{vr.ack_mm} (max |diff| {vr.out_diff}); builds {r['builds']}; {r['s']:.1f} s",
            flush=True,
        )
        for line in (va.notes + vr.notes)[:30]:
            print("  " + line)
    metrics.record("tails_iso_canary_mismatches", int(canary.bystander_mm))
    metrics.record("tails_iso_poisons", int(poison.n))
    metrics.record("tails_iso_poisoned_buffers", int(poison.bufs))
    metrics.record("tails_iso_fallback_chunks", int(fallback))
    metrics.record("tails_iso_model_loads", int(loads))
    metrics.record("tails_iso_compile_s", round(bench.compile_s, 1))
    metrics.record("tails_iso_s", round(wall, 1))
    print(
        f"TAILS-ISO: canary {canary.bystander_mm}, poisons {poison.n} ({poison.bufs} buffers), fallback {fallback}, model loads {loads}, all-chunk tails calls "
        f"{reach.all}; wall {wall:.1f} s (compile {bench.compile_s:.1f} s)",
        flush=True,
    )
    for line in (canary.notes + bench.build_notes)[:20]:
        print("  " + line)
    assert loads <= 1, f"{loads} model loads: one at most (the held load; a fresh process loads it once)"
    assert poison.n == 2 * (len(CHUNKS[CASE]) + 2), f"{poison.n} poisons: one before every case-chunk call"
    assert fallback == 0, f"{fallback} packed chunks did not run the one call"
    assert canary.bystander_mm == 0, "the never-used canary slot changed"
    ne, en = res["noeng"]["n"], res["eng"]["n"]
    assert ne["engine"] == 0 and ne["engmode"] == 0, "noeng: the case chunk took the gather engine"
    assert ne["owned"] > 0 and ne["basic"] > 0, "noeng: Hide.tails' owned branch never ran in the case chunk"
    assert ne["sends"] > 0 and ne["rows"] > 0, "noeng: owned_tails_send never sent a tail row in the case chunk"
    assert en["engine"] > 0 and en["engmode"] > 0, "eng: GATHER_ENGINE_ALWAYS=on, but the case took no engine tails"
    assert en["basic"] == 0 and en["owned"] == 0 and en["sends"] == 0, "eng: the case chunk took the basic plan"
    assert en["oob"] > 0, "eng: no engine launch carried the tails piece (_e_tails returned early)"
    for name in VARIANTS:
        r = res[name]
        va, vr, n = r["alone"], r["repeat"], r["n"]
        assert n["other"] == 0, f"{name}: a Hide.tails call had neither an owned group nor the engine"
        assert n["trimmed"] > 0, f"{name}: no tail plan was trimmed to its segment's end in the case chunk"
        assert va.out_mm + va.served_mm + va.ack_mm == 0 and va.out_diff == 0, f"{name}: prompt isolation broken"
        assert va.bystander_mm == 0, f"{name}: a bystander slot changed"
        assert vr.out_mm + vr.served_mm + vr.ack_mm == 0 and vr.out_diff == 0, f"{name}: the repeat differs"
