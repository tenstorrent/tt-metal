# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""LF.1 (OWNER 2026-12-15), the second standing long-history unit: self-consistency of the long-history-only paths at
REAL histories, in the gate's accuracy load (BATCH_SHARED, no other model load; DECODER_SKIP=decode as served, FIX.28).

At each history h of LC_POS (default 262144 and 1024000) and each case
    single  one 8192-token request: the chunk [h, h + 8192) after its real previous chunk [h - 8192, h) (PACKED=off)
    4x2k    a packed chunk of four 2048-token segments, each in its own slot at [h, h + 2048) after its real previous
            chunk [h - 2048, h) (PACKED=on: the glued path); segment k reads the text from k x 4096 (the ladder's
            history: tests/packed/ladder_common.packed_ladder, the agentic text at those positions, a fresh slot's
            zeros below the previous chunk)
the same chunk runs once a side on the same state (before each, the previous chunk again with every long path off, so
every side starts from the same bytes: window / engram carries, served caches). All switches are call-time:
    a        every long-history path OFF: the plain full top-k (indexer.force_block_select(False)), the gather engine
             off (gather_engine.force(False) / single_gather.force(False)): the exact path the golden verifies at
             short context
    c        the block top-k FORCED on every eligible indexer call, everything else as a; every block top-k checked
             against the plain top-k of the same scores on the device (BSEL_CHECK): tie rows (sets differing only by
             keys tied at the 512th value, orders differing only among equal scores), ids outside the plain set
             (mismatches, must be 0)
    s        the SERVED configuration: the gate's env unchanged (the packed stack; the block top-k and the engine
             where their thresholds / rule turn them on at h; OV-142)
    fe       c + the gather engine FORCED at every history (GATHER_ENGINE_ALWAYS=on: packed GE.1, single GS.1)
    fea      (4x2k) a + the gather engine FORCED: the engine with the plain top-k (the served path between the
             engine's rule, tt/gather_engine.pick, and the block top-k's threshold, e.g. 4x2k at 262144: CP.3). The
             engine runs the index top-k as an engine region ('topk', i), i.e. on the region's compute sub-device (the
             matmul grid, 110 cores) instead of the whole grid (120), and the plain top-k's tie order follows its core
             count (known_issues DS41-427; DS41-576 saw the same through PB.6L, which CP.3 deleted with its sides
             fl / fla)
    ag       (4x2k, only when fea differs from a) a, with only the plain top-k calls fea ran inside a region run on
             the region's grid (cores.nonmm_on_mm_grid, no region, no engine), each beside the whole-grid top-k of
             the same scores (tie rows / mismatches as c's)
Per side every executed layer's output (every chip's streams / pre bytes) and every served cache write of the chunk
(window ring rows, compressed KV and index-key records of the chunk's positions, every slot) are digested.
Pass: fe == c byte for byte (the engine moves data); c vs a may differ only from the first layer at or after an
indexer layer where a tie row was seen (the block top-k is exact up to ties), c's mismatches 0; fea vs a only as ag
explains it: ag == fea byte for byte (the whole difference is the top-k's grid, none of it the engine's data
movement), ag's region-grid top-k differs from the whole-grid one at ties only, and nothing differs before the first
layer with such a tie; s == c byte for byte when s took the block top-k on its eligible calls, s == fea when it ran
the engine with the plain top-k, s == a when it ran none (mixed: a, up to ties);
in c / fe every eligible indexer call took the block top-k (> 0 calls, BSEL_CHECK calls == the calls that chose it),
fe's and fea's engine took the chunk; a ran none of them; s ran what the thresholds / rule choose at h, and at the
longest history they choose the block top-k and the engine (a later threshold or structure change fails here instead
of passing on a silent fallback). When fea differs beyond ag, every differing record (layer order) is printed.

Metrics (gated lc_*_paths_on == 1): lc_<case>_p<h>_max_abs_diff (s vs a, every layer output and served write; a digest
difference with equal values records 1e-30), lc_<case>_p<h>_tie_rows (c's tie rows + ag's: set ties + order ties),
lc_<case>_p<h>_paths_on (1 = every forced path ran, none in a, s as its thresholds say; ``paths``: what each side ran);
diagnostics lc_<case>_p<h>_{served_paths,shipped_paths,diff_records_*,first_diff_layer_*,max_abs_diff_fea,...}.

    BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_paths_consistency.py
(LC_POS=262144 LC_CASES=4x2k: DS41-576's reproducer alone.)
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import os
import sys
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request: take this file's)
CHUNK, PAD_ID = _pc.CHUNK, _pc.PAD_ID

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True
BATCH_ITEM_VARS = ("LC_POS", "LC_CASES")
BATCH_MAX_SEQ = 1032192  # every slot's capacity, 1024000 + a chunk (core/batch.SEQ_MARK: one line)
CAP = 1032192
POS = (262144, 1024000)
SEG, SHIFT = 2048, 4096  # 4x2k: segment length; segment k reads the text from k x SHIFT (the ladder's)
SENT = 0xFFFFFFFF
KEEP = ("a", "c")  # the reference sides (host values kept)
BLOCK_SIDES = ("c", "fe")  # the block top-k forced
ENGINE_SIDES = ("fe", "fea")  # the gather engine forced
# the settings the served side runs as the gate's env sets them (recorded per side)
SERVED_KEYS = (
    "PACKED_GATHER_ENGINE",
    "GATHER_ENGINE_ALWAYS",
    "GATHER_ENGINE_MIN_HIST",
    "GATHER_ENGINE_RULE",
    "GATHER_ENGINE_LONG_HIST",
    "GATHER_ENGINE_LONG_COUNT",
    "SINGLE_GATHER_ENGINE",
    "SINGLE_GATHER_ENGINE_MIN_HIST",
    "INDEXER_BLOCK_SELECT",
    "INDEXER_BLOCK_SELECT_MIN",
    "INDEXER_BLOCK_SELECT_MIN_PACKED",
    "POS_DYNAMIC",
)


def _rec(name: str, value, **kw) -> None:
    """metrics.record without F276's text tag (BRINGUP_POS_TOKENS): the gate's glob lc_*_paths_on has no trailing *,
    so ``..._paths_on_t<text>`` would be MISSING (DS41-577); the unit's text is fixed by its command (agentic_cc)."""
    old = os.environ.pop("BRINGUP_POS_TOKENS", None)
    try:
        metrics.record(name, value, **kw)
    finally:
        if old is not None:
            os.environ["BRINGUP_POS_TOKENS"] = old


def _positions() -> list[int]:
    v = os.environ.get("LC_POS", "").strip()
    pts = [int(x) for x in v.split(",") if x.strip()] if v else list(POS)
    assert all(p % CHUNK == 0 and CHUNK <= p and p + CHUNK <= CAP for p in pts), pts
    return pts


def _cases() -> list[str]:
    v = os.environ.get("LC_CASES", "").strip()
    return [c for c in v.split(",") if c] if v else ["single", "4x2k"]


def _mod(name: str):
    return importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{name}")


def _u32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int64) & 0xFFFFFFFF


def _bytes(t: torch.Tensor) -> bytes:
    return t.detach().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _classify(acc: dict, tie_layers: set, layer, out, plain, logits) -> None:
    """Two top-k id lists of the same scores (``out`` and ``plain``, device tensors) row by row, both read at once, a
    chip's scores read only when one of its rows differs: equal lists; the same set in another order with the same
    score sequence (an order tie); sets that differ only by keys tied at the 512th value (a set tie); else every id
    outside the other set is a mismatch, and a same-set row whose score sequence differs is an order mismatch (the id
    lists are value-sorted: it would not be a tie)."""
    import ttnn

    acc["calls"] += 1
    mine_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(out)]
    plain_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(plain)]
    chips = ttnn.get_device_tensors(logits)
    for c, (mine, pl) in enumerate(zip(mine_c, plain_c)):
        scores = None
        for r in range(mine.shape[0]):
            a, b = mine[r], pl[r]
            acc["rows"] += 1
            if torch.equal(a, b):
                continue
            ka, kb = a != SENT, b != SENT
            if scores is None:  # (this chip's scores, once)
                scores = ttnn.to_torch(chips[c]).reshape(mine.shape[0], -1).float()
            sa, sb = set(a[ka].tolist()), set(b[kb].tolist())
            va, vb = scores[r, a[ka]], scores[r, b[kb]]
            if sa == sb:
                if va.shape == vb.shape and torch.equal(va, vb):
                    acc["order_ties"] += 1
                    tie_layers.add(layer)
                else:
                    acc["order_mismatches"] += 1
                continue
            if torch.equal(torch.sort(va, descending=True).values, torch.sort(vb, descending=True).values):
                acc["set_ties"] += 1
                tie_layers.add(layer)
            else:
                acc["mismatches"] += len(sa ^ sb)


def _acc() -> dict:
    return dict(calls=0, rows=0, set_ties=0, order_ties=0, mismatches=0, order_mismatches=0)


class TieCheck:
    """BSEL_CHECK (side c): after every block top-k, the plain top-k of the same scores (the off path's op) on the
    device, compared by ``_classify``. Counts per layer."""

    def __init__(self, layer_of: dict):
        self.on, self.layer_of = False, layer_of
        self.reset()

    def reset(self):
        self.acc = _acc()
        self.tie_layers: set = set()

    def __call__(self, ix, logits, out, keys_vl):
        if not self.on:
            return
        IX = sys.modules[type(ix).__module__]
        vl = dict(valid_length=int(keys_vl)) if isinstance(keys_vl, int) else dict(valid_length_tensor=keys_vl)
        plain = IX.topk_large_indices(logits, k=ix.topk, **vl)
        _classify(self.acc, self.tie_layers, self.layer_of.get(id(ix), -1), out, plain, logits)
        import ttnn

        ttnn.deallocate(plain)


class GridTie:
    """The plain index top-k's core grid (DS41-427: its tie order follows its core count). Mode ``record`` (side fea):
    per plain top-k call (no block_max_tensor) whether it ran inside a gather-hide region (on the region's compute
    sub-device, the matmul grid). Mode ``grid`` (side ag, every long path off, no region): the calls fea ran inside a
    region run on that grid (cores.nonmm_on_mm_grid: sub_cores -> the matmul grid, the same program as in the region),
    each beside the whole-grid top-k of the same scores (the off path's), compared by ``_classify``."""

    def __init__(self, layer: list):
        self.mode, self.flags, self.layer = None, [], layer
        self.reset()

    def reset(self):
        self.n, self.acc, self.tie_layers = 0, _acc(), set()

    def wrap(self, orig, glb):
        def topk_large_indices(x, **kw):
            if self.mode is None or "block_max_tensor" in kw:
                return orig(x, **kw)
            n = self.n
            self.n += 1
            if self.mode == "record":
                self.flags.append(bool(glb["in_region"]()))
                return orig(x, **kw)
            if n >= len(self.flags) or not self.flags[n]:
                return orig(x, **kw)
            with glb["cores"].nonmm_on_mm_grid():
                out = orig(x, **kw)
            whole = orig(x, **kw)
            _classify(self.acc, self.tie_layers, self.layer[0], out, whole, x)
            import ttnn

            ttnn.deallocate(whole)
            return out

        return topk_large_indices


class Count:
    """BSEL_CHECK (sides a, b): counts the block top-k calls (no device op, no host read: the engine may be running)."""

    def __init__(self):
        self.on, self.calls = False, 0

    def __call__(self, ix, logits, out, keys_vl):
        if self.on:
            self.calls += 1


class Record:
    """One side's digests (layer outputs, served writes); the reference sides (KEEP: a, c) keep their host values,
    every later side takes its max abs difference to each of them where a digest differs (at add time: one side's
    values in host memory a reference)."""

    def __init__(self, name: str, keep: bool, refs: list):
        self.name, self.keep, self.refs = name, keep, refs
        self.dig, self.val, self.md = {}, {}, {}

    def add(self, key, parts: list, vals: list | None = None) -> None:
        d = hashlib.sha256()
        for p in parts:
            d.update(_bytes(p))
        self.dig[key] = d.hexdigest()
        vals = parts if vals is None else vals
        if self.keep:
            self.val[key] = vals
        for ref in self.refs:
            if ref.dig.get(key) != self.dig[key]:
                self.md[(ref.name, key)] = _maxabs(ref.val.get(key), vals)

    def maxdiff(self, ref: "Record", key) -> float:
        if ref.dig.get(key) == self.dig.get(key):
            return 0.0
        return self.md.get((ref.name, key), float("inf"))


def _maxabs(rv, parts: list) -> float:
    """Max abs difference of two value lists (a digest difference with equal values records 1e-30)."""
    if rv is None or len(rv) != len(parts):
        return float("inf")
    worst = 1e-30
    for x, y in zip(rv, parts):
        if x.shape != y.shape:
            return float("inf")
        dd = torch.nan_to_num((x.float() - y.float()).abs(), nan=float("inf"))
        worst = max(worst, float(dd.max()) if dd.numel() else 0.0)
    return worst


def _layer(k) -> int:
    return int(k[1])


def _order(k):
    return (int(k[1]), str(k))


def _chunk_rows(c, p0: int, p1: int):
    """A compressed cache's records of token positions [p0, p1) in natural order: (raw rows as stored, the values)
    read from the chips' local rows holding them only (TtServedRows._natural's layout: per W block, each owner's
    stripe of ``stripe / ratio`` rows)."""
    import ttnn

    CMP = sys.modules[type(c).__module__]
    slab = c.served if (c.fp8 or c.bfp4_served) else (c.slab if c.slab is not None else c.served)
    r = int(c.ratio)
    hs = int(c.stripe) // r
    per = int(c.owners) * hs
    n0, n1 = p0 // r, -(-p1 // r)
    b0, b1 = n0 // per, (n1 - 1) // per + 1
    lo, hi = b0 * hs, b1 * hs
    sl = slab.slice_rows(lo, hi)
    shards = [ttnn.to_torch(t).reshape(hi - lo, slab.width) for t in ttnn.get_device_tensors(sl)]
    ttnn.deallocate(sl)
    if c.tp_axis is None:  # (replicated over TP: mesh column 0's copy of every SP row)
        shards = shards[:: c.geo.tp]
    assert len(shards) == int(c.owners), (len(shards), c.owners)
    nat = torch.stack([s.reshape(b1 - b0, hs, -1) for s in shards], dim=1).reshape((b1 - b0) * per, -1)
    raw = nat[n0 - b0 * per : n1 - b0 * per].contiguous()
    if c.fp8:
        val = CMP.fp8_rows_decode(raw)
    elif c.bfp4_served:
        val = CMP.bfp4_rows_decode(raw)
    else:
        val = raw.float()
    return raw, val


def _served_writes(state, layers, p0: int, p1: int) -> dict:
    """{(layer, name): (raw parts, value parts)} of a slot's served records of the chunk's positions [p0, p1): the
    window ring's rows it holds (and the served snapshot), the compressed KV and index-key records."""
    out = {}
    for i in layers:
        w = state.window.get(i)
        if w is not None:
            ring = w._ring_natural(p0, p1)
            parts = [ring]
            if getattr(w, "snap", None) is not None:
                parts += list(w.snapshot_host())
            out[(i, "0_window_kv")] = (parts, parts)
        if i in state.compress and i not in state.shared_compress:
            for name, c in state.compress[i].by_config().items():
                raw, val = _chunk_rows(c, p0, p1)
                out[(i, name)] = ([raw], [val])
    return out


@mesh_parametrize(timeout_s=7200)
def test_long_paths_consistency(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192 (the load's chunk)"
    import ttnn
    from models.demos.common.bringup.testing.profile import PositionGolden

    PD = _mod("packed_device")
    IX = _mod("indexer")
    GH = _mod("gather_hide")
    GE = _mod("gather_engine")
    SG = _mod("single_gather")
    IK = _mod("index_keys")
    PC = _mod("page_copy")
    ChunkDescriptor, Segment = _mod("packed").ChunkDescriptor, _mod("packed").Segment
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    positions, cases = _positions(), _cases()
    t_unit = time.time()
    layers = list(S.layers())
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import table_seq

    if table_seq(int(S.data["target"]["seq"]), CHUNK) < CAP:  # (a process of this run alone: no batch hint, DS41-279)
        monkeypatch.setitem(S.data["target"], "seq", CAP)
    model = S.hooks().device_model(mesh_device, S, layers, lm_head=False)
    assert model.chunk == CHUNK, model.chunk
    assert CAP <= model.max_seq, f"the load's tables reach {model.max_seq} < {CAP} (BATCH_MAX_SEQ)"
    text = PositionGolden(S, 3 * SHIFT + max(positions), CHUNK).tokens()

    # (DS41-311: the held model's indexers may be instances of a class of an earlier module object than sys.modules'
    # after an in-place reload: their hooks are their own module's globals; set both)
    ixs = {i: b.indexer for i, b in model.blocks.items() if getattr(b, "indexer", None) is not None}
    assert ixs, "no indexer layer"
    layer_of = {id(x): i for i, x in ixs.items()}
    gl = [type(next(iter(ixs.values()))).block_topk.__globals__, vars(IX)]
    gl = list({id(d): d for d in gl}.values())

    # every use_block_select decision of the indexer calls (single: TtIndexer.__call__; packed: the glued ring)
    decisions = []

    def _wrap(orig, glb):
        def use_block_select(ix, kv_len, t, packed=False):
            got = orig(ix, kv_len, t, packed=packed)
            if sys._getframe(1).f_code.co_filename.endswith(("packed_glued.py", "indexer.py")):
                parts = dict(
                    on=bool(glb["block_select_on"]()),
                    ok=bool(getattr(ix, "bsel_ok", False)),
                    room=bool(glb["bsel_blocks"](t) >= ix.topk),
                    fits=bool(glb["two_level_fits"](t, ix.topk)),
                )
                elig = all(parts.values())
                due = bool(elig and int(kv_len) >= glb["bsel_min"](packed))  # (the shipped thresholds' choice)
                decisions.append(
                    dict(
                        elig=elig, due=due, got=bool(got), kv=int(kv_len), t=int(t), layer=layer_of.get(id(ix)), **parts
                    )
                )
            return got

        return use_block_select

    for d in gl:
        monkeypatch.setitem(d, "use_block_select", _wrap(d["use_block_select"], d))

    dec_calls = dict(n=0, whole=0)
    orig_decode = IK._decode

    def _decode(cache, buf, lo, hi):
        if hi > lo and IK._PENDING is None:
            dec_calls["n"] += 1
            dec_calls["whole"] += int(PC.dyn("decode"))
        return orig_decode(cache, buf, lo, hi)

    monkeypatch.setitem(vars(IK), "_decode", _decode)
    counter, tie = Count(), TieCheck(layer_of)
    cur_layer = [layers[0]]  # (the layer being enqueued: on_layer runs after each)
    grid = GridTie(cur_layer)
    for d in gl:
        monkeypatch.setitem(d, "topk_large_indices", grid.wrap(d["topk_large_indices"], d))

    def side_ctx(side: str):
        st = contextlib.ExitStack()
        if side == "s":  # the served configuration: the gate's env as is (the packed stack)
            return st
        for d in gl:  # the block top-k on every eligible call (BLOCK_SIDES), else the plain full top-k
            st.enter_context(d["force_block_select"](side in BLOCK_SIDES))
        if side in ENGINE_SIDES:  # the gather engine at every history (packed GE.1, single GS.1)
            st.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "on"))
        else:
            st.enter_context(GE.force(False))
            st.enter_context(SG.force(False))
        return st

    def run(case: str, h: int, prev: bool, states, on_layer=None) -> int:
        """The case's chunk at h (``prev``: its previous chunk); returns the chunk's first position."""
        if case == "single":
            s = h - CHUNK if prev else h
            desc = ChunkDescriptor.single(CHUNK, 0, s, s + CHUNK)
            with _pc.packed("off"):
                PD.run_chunk(model, desc, text[s : s + CHUNK].long(), states, layers, last=False, on_layer=on_layer)
        else:
            s = h - SEG if prev else h
            desc = ChunkDescriptor.packed(CHUNK, [Segment(k, s, s + SEG) for k in range(len(states))])
            ids = desc.pack_ids([text[k * SHIFT + s : k * SHIFT + s + SEG].long() for k in range(len(states))])
            with _pc.packed("on"):
                PD.run_chunk(model, desc, ids, states, layers, last=False, on_layer=on_layer)
        model.sync()
        return s

    def host_parts(hh) -> list | None:
        if hasattr(hh, "tensors"):
            ts = list(hh.tensors())
        elif isinstance(hh, ttnn.Tensor):
            ts = [hh]
        else:  # (a layer the decoder skip does not run)
            return None
        return [ttnn.to_torch(dt) for t in ts for dt in ttnn.get_device_tensors(t)]

    def one_side(case: str, h: int, side: str, states, recs: dict) -> dict:
        with side_ctx("a"):  # the previous chunk, every long path off: the same state before every side
            for d in gl:
                d["BSEL_CHECK"][0] = None
            run(case, h, True, states)
        rec = recs[side] = Record(side, keep=side in KEEP, refs=[recs[x] for x in KEEP if x in recs])
        check = tie if side == "c" else counter
        for d in gl:
            d["BSEL_CHECK"][0] = check
        if side == "c":
            tie.reset()
        counter.calls = 0
        decisions.clear()
        for k in dec_calls:
            dec_calls[k] = 0
        gh0, sg0, hg0 = int(GH.STATS.get("engine_chunks", 0)), int(SG.STATS.get("chunks", 0)), dict(GH.STATS)
        executed = []

        nxt = {x: y for x, y in zip(layers, layers[1:])}

        def on_layer(i, hh):
            cur_layer[0] = nxt.get(i, i)
            parts = host_parts(hh)
            if parts is None:
                return
            executed.append(i)
            rec.add(("out", i), parts)

        cur_layer[0] = layers[0]
        if side == "fea":
            grid.flags = []
        grid.reset()
        t0 = time.time()
        with side_ctx(side):
            env = {k: settings.get(k) for k in SERVED_KEYS}
            check.on = True
            grid.mode = {"fea": "record", "ag": "grid"}.get(side)
            try:
                s = run(case, h, False, states, on_layer=on_layer)
            finally:
                check.on = False
                grid.mode = None
        dt = time.time() - t0
        n = CHUNK if case == "single" else SEG
        for k, st in enumerate(states):
            for (i, name), (raw, val) in _served_writes(st, layers, s, s + n).items():
                rec.add(("served", i, k, name), raw, val)
        eng = (int(GH.STATS.get("engine_chunks", 0)) - gh0) if case != "single" else (int(SG.STATS["chunks"]) - sg0)
        out = dict(
            block=tie.acc["calls"] if side == "c" else counter.calls,
            decisions=list(decisions),
            engine=eng,
            pieces=sum(int(GH.STATS.get(x, 0)) - int(hg0.get(x, 0)) for x in ("prefetch", "flushed")),
            regions=int(GH.STATS.get("regions", 0)) - int(hg0.get("regions", 0)),
            dec=dict(dec_calls),
            env=env,
            executed=executed,
            s=round(dt, 1),
        )
        if side == "c":
            out["tie"] = dict(tie.acc)
            out["tie_layers"] = sorted(x for x in tie.tie_layers if x is not None)
        if side == "fea":
            out["region_topk"] = sum(grid.flags)
        if side == "ag":
            out["grid"] = dict(grid.acc)
            out["grid_tie_layers"] = sorted(grid.tie_layers)
        taken = sum(x["got"] for x in decisions)
        print(
            f"[{case} p{h} {side}] {dt:.1f} s; block {out['block']} ({taken} taken of {len(decisions)} decisions, "
            f"eligible {sum(x['elig'] for x in decisions)}, due {sum(x['due'] for x in decisions)}); engine {eng}; "
            f"basic-plan gathers {out['pieces']}, regions {out['regions']}; key decodes {out['dec']}; "
            f"executed layers {executed[0] if executed else None}..{executed[-1] if executed else None}"
            + (f"; ties {out['tie']} at layers {out['tie_layers']}" if side == "c" else "")
            + (f"; plain top-k calls in a region {out['region_topk']} of {len(grid.flags)}" if side == "fea" else "")
            + (
                f"; region-grid vs whole-grid top-k {out['grid']} at layers {out['grid_tie_layers']}"
                if side == "ag"
                else ""
            ),
            flush=True,
        )
        if decisions and not any(x["elig"] for x in decisions):
            print(f"  [{side}] no eligible indexer call: {decisions[:3]}", flush=True)
        return out

    def diff(recs, x: str, y: str) -> list:
        keys = set(recs[x].dig) | set(recs[y].dig)
        return sorted((k for k in keys if recs[x].dig.get(k) != recs[y].dig.get(k)), key=_order)

    def maxabs(recs, x: str, ref: str, keys: list) -> float:
        return max([recs[x].maxdiff(recs[ref], k) for k in keys] + [0.0])

    failed = []
    skip0 = model.skip_mode
    if skip0 != "decode":
        model.use_decoder_skip("decode")  # (the serving mode, FIX.28: host lists only)
    try:
        for h in positions:
            for case in cases:
                assert case in ("single", "4x2k"), case
                tag = f"lc_{case}_p{h}"
                single = case == "single"
                sides = ["a", "c", "s", "fe"] + ([] if single else ["fea"])
                states = [model.new_state(CAP) for _ in range(1 if single else 4)]  # (one capacity, DS41-381)
                recs, res = {}, {}
                try:
                    for side in sides:
                        res[side] = one_side(case, h, side, states, recs)
                    if not single and diff(recs, "fea", "a"):  # the plain top-k's grid alone (DS41-427)
                        res["ag"] = one_side(case, h, "ag", states, recs)
                finally:
                    for st in states:
                        st.free()
                a, c, s_, fe = res["a"], res["c"], res["s"], res["fe"]
                why = []
                # ---- which long paths ran, per side
                for side, r in res.items():
                    if not r["decisions"]:
                        why.append(f"{side}: no indexer call (use_block_select never called)")
                        continue
                    if side == "s":
                        continue
                    if side not in BLOCK_SIDES:
                        if r["block"] or any(x["got"] for x in r["decisions"]):
                            why.append(f"{side}: the block top-k ran (block {r['block']}) though off")
                        if side not in ENGINE_SIDES and r["engine"]:
                            why.append(f"{side}: the engine took {r['engine']} chunks though off")
                        continue
                    wrong = [x for x in r["decisions"] if x["got"] != x["elig"]]
                    if wrong:
                        why.append(f"{side}: {len(wrong)} indexer calls not on the forced block path: {wrong[:3]}")
                    taken = sum(x["got"] for x in r["decisions"])
                    if taken == 0:
                        why.append(f"{side}: the forced block top-k ran on no indexer call: {r['decisions'][:3]}")
                    if r["block"] != taken:
                        why.append(f"{side}: the block top-k ran {r['block']} times, {taken} calls chose it")
                    if side != "fe" and r["engine"]:
                        why.append(f"{side}: the engine took {r['engine']} chunks though off")
                for side in ENGINE_SIDES:
                    if side in res and res[side]["engine"] != 1:
                        why.append(f"{side}: the forced gather engine took {res[side]['engine']} chunks (want 1)")
                # ---- what the served configuration (side s, the gate's env) ran, and what the thresholds say at h
                if single:
                    ship_eng = settings.get("SINGLE_GATHER_ENGINE") == "on" and CHUNK >= int(
                        settings.get("SINGLE_GATHER_MIN_CHUNK")
                    )
                    ship_eng = ship_eng and h >= int(settings.get("SINGLE_GATHER_ENGINE_MIN_HIST"))
                else:  # CP.3: the packed rule on the chunk's segment histories (every segment at h here)
                    ship_eng = settings.get("PACKED_GATHER_ENGINE") == "on"
                    ship_eng = ship_eng and GE.pick([h] * len(states), int(settings.get("GATHER_ENGINE_MIN_HIST")))
                elig_s = [x for x in s_["decisions"] if x["elig"]]
                s_block = sum(x["got"] for x in s_["decisions"])
                ran_s = [p for p, on in (("block", s_block > 0), ("engine", s_["engine"] > 0)) if on]
                ship_block = bool(elig_s) and all(x["due"] for x in elig_s)
                shipped = [p for p, on in (("block", ship_block), ("engine", ship_eng)) if on]
                if ("block" in ran_s) != ship_block or ("engine" in ran_s) != ship_eng:
                    why.append(f"s: ran {ran_s}, the thresholds choose {shipped} at {h}")
                if h == max(POS) and shipped != ["block", "engine"]:
                    why.append(f"at {h} the shipped thresholds no longer choose the block top-k / engine: {shipped}")
                ran = {
                    side: [
                        p
                        for p, on in (
                            ("block", res[side]["block"] > 0),
                            ("engine", res[side]["engine"] > 0),
                        )
                        if on
                    ]
                    for side in res
                }
                paths_on = int(not why)
                # ---- the comparisons (every executed layer's output, every served write of the chunk)
                ties = c["tie"]["set_ties"] + c["tie"]["order_ties"]
                tl = c["tie_layers"]
                d_ca, d_sa = diff(recs, "c", "a"), diff(recs, "s", "a")
                d_fe = diff(recs, "fe", "c")
                d_fea = diff(recs, "fea", "a") if not single else []
                ag = res.get("ag")
                d_ag = diff(recs, "ag", "fea") if ag is not None else []
                gacc = ag["grid"] if ag is not None else _acc()
                gtl = ag["grid_tie_layers"] if ag is not None else []
                gties = gacc["set_ties"] + gacc["order_ties"]
                first_ca = min((_layer(k) for k in d_ca), default=-1)
                mad = maxabs(recs, "s", "a", d_sa)
                if c["tie"]["mismatches"] or c["tie"]["order_mismatches"]:
                    failed.append(f"{tag}: the block top-k is not the plain top-k up to ties: {c['tie']}")
                if d_ca and not (tl and first_ca >= min(tl)):
                    failed.append(
                        f"{tag}: block vs plain top-k outputs differ from layer {first_ca} ({len(d_ca)} records, "
                        f"first {d_ca[:6]}) not explained by a tie (tie rows {ties} at layers {tl})"
                    )
                if d_fe:
                    failed.append(
                        f"{tag}: the gather engine changed bytes (fe vs c): {len(d_fe)} records, first {d_fe[:6]}, "
                        f"max abs {maxabs(recs, 'fe', 'c', d_fe):.3e}"
                    )
                # fea (the engine, the plain top-k) vs a: explained only when the off path with just the in-region
                # top-k calls on the region's grid (ag) gives fea's bytes exactly, that grid's top-k differs from the
                # whole grid's at ties only, and nothing differs before the first layer with such a tie
                fea_bad = False
                if d_fea:
                    first_fea = min(_layer(k) for k in d_fea)
                    fea_bad = not (
                        ag is not None
                        and not d_ag
                        and not (gacc["mismatches"] or gacc["order_mismatches"])
                        and bool(gtl)
                        and first_fea >= min(gtl)
                    )
                    if fea_bad:
                        failed.append(
                            f"{tag}: the gather engine with the plain top-k changed bytes (fea vs a) beyond the "
                            f"top-k's region-grid ties: {len(d_fea)} records from layer {first_fea}, first "
                            f"{d_fea[:6]}, max abs {maxabs(recs, 'fea', 'a', d_fea):.3e}; ag vs fea {len(d_ag)} "
                            f"records (first {d_ag[:6]}); region-grid top-k {gacc} at layers {gtl}"
                        )
                # s against the forced side with its choices: c (block on every eligible call), fea (the engine with
                # the plain top-k), a (none); mixed: a, up to ties
                if s_block and s_block == len(elig_s):
                    s_ref = "c"
                    d_s = diff(recs, "s", "c")
                    s_bad = d_s
                elif s_["engine"] and not s_block and "fea" in res:
                    s_ref = "fea"
                    d_s = diff(recs, "s", "fea")
                    s_bad = d_s
                else:
                    s_ref = "a"
                    d_s = d_sa
                    s_bad = [k for k in d_s if not (s_block and tl and _layer(k) >= min(tl))]
                if s_bad:
                    failed.append(
                        f"{tag}: the served configuration (s, the gate's env: ran {ran_s}) vs {s_ref}: {len(s_bad)} "
                        f"records differ beyond ties, first {s_bad[:6]}, max abs {maxabs(recs, 's', s_ref, s_bad):.3e}"
                    )
                failed += [f"{tag}: {w}" for w in why]
                # ---- metrics
                rm = _rec
                rm(f"{tag}_max_abs_diff", mad)
                rm(f"{tag}_tie_rows", ties + gties)
                rm(f"{tag}_block_tie_rows", ties)
                rm(f"{tag}_grid_tie_rows", gties)
                rm(f"{tag}_grid_mismatches", gacc["mismatches"] + gacc["order_mismatches"])
                rm(f"{tag}_grid_rows", gacc["rows"])
                rm(f"{tag}_paths_on", paths_on, paths=json.dumps(ran), why="; ".join(why)[:500])
                rm(f"{tag}_served_paths", ",".join(ran_s) or "none")
                rm(f"{tag}_shipped_paths", ",".join(shipped) or "none")
                rm(f"{tag}_set_tie_rows", c["tie"]["set_ties"])
                rm(f"{tag}_order_tie_rows", c["tie"]["order_ties"])
                rm(f"{tag}_mismatches", c["tie"]["mismatches"])
                rm(f"{tag}_order_mismatches", c["tie"]["order_mismatches"])
                rm(f"{tag}_block_rows", c["tie"]["rows"])
                rm(f"{tag}_first_tie_layer", min(tl) if tl else -1)
                rm(f"{tag}_layers_compared", len(a["executed"]))
                rm(f"{tag}_records_compared", len(recs["a"].dig))
                rm(f"{tag}_diff_records_ca", len(d_ca))
                rm(f"{tag}_first_diff_layer_ca", first_ca)
                rm(f"{tag}_diff_records_sa", len(d_sa))
                rm(f"{tag}_diff_records_s_vs_{s_ref}", len(d_s))
                rm(f"{tag}_diff_records_fe", len(d_fe))
                rm(f"{tag}_engine_chunks_fe", fe["engine"])
                rm(f"{tag}_block_calls_fe", fe["block"])
                rm(f"{tag}_chunk_s", {k: r["s"] for k, r in res.items()})
                if not single:
                    rm(f"{tag}_diff_records_fea", len(d_fea))
                    rm(f"{tag}_first_diff_layer_fea", min((_layer(k) for k in d_fea), default=-1))
                    rm(f"{tag}_max_abs_diff_fea", maxabs(recs, "fea", "a", d_fea))
                    rm(f"{tag}_region_topk_calls_fea", res["fea"]["region_topk"])
                    rm(f"{tag}_engine_chunks_fea", res["fea"]["engine"])
                    rm(f"{tag}_diff_records_ag_vs_fea", len(d_ag) if ag is not None else -1)
                print(
                    f"{tag}: served env {s_['env']}; paths ran {ran} (thresholds at {h}: {shipped}); on {paths_on}; "
                    f"s vs a max abs {mad:.3e} ({len(d_sa)} of {len(recs['a'].dig)} records differ); c vs a "
                    f"{len(d_ca)} from layer {first_ca}; fe vs c {len(d_fe)}; fea vs a {len(d_fea)}; "
                    f"ag vs fea {len(d_ag) if ag is not None else None}; ties {c['tie']} at layers {tl}; region-grid "
                    f"top-k ties {gacc} at layers {gtl}",
                    flush=True,
                )
                if fea_bad:  # every differing record of fea vs a (layer order)
                    lines = [f"  [{tag} fea] {len(d_fea)} records differ from a (layer order):"]
                    for k in d_fea:
                        lines.append(f"    {k}: max abs {recs['fea'].maxdiff(recs['a'], k):.3e}")
                    print("\n".join(lines), flush=True)
    finally:
        for d in gl:
            d["BSEL_CHECK"][0] = None
        monkeypatch.undo()
        if model.skip_mode != skip0:
            model.use_decoder_skip(skip0)
    _rec("lc_unit_s", round(time.time() - t_unit, 1))
    assert not failed, "\n".join(failed)
