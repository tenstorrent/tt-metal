# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""LF.1 (OWNER 2026-12-15: "one 4x2k run with forced on as a default part of the suite"): test_packed_reference's
packed chunk (4 slots loaded with the golden state at 51200, lanes n = 2048, 2048, 1600, 777, every segment vs golden
chunk_10 within drift-last.json's limits: no new limit) with every path that normally turns on only at long history
forced on IN-PROCESS (call-time switches and module hooks; no environment change, no other model load):

* the block top-k (PB.BM / TK.1: main's block maxima through the score op's batched writer + main's two-level
  topk_large_indices, narrow for k <= 512) on every indexer call whose capacity fits main's two-level width
  (indexer.force_block_select(True); its threshold INDEXER_BLOCK_SELECT_MIN_PACKED auto = 196608 keys);
* the packed gather engine (GE.1; GATHER_ENGINE_ALWAYS=on, call-time; its threshold GATHER_ENGINE_MIN_HIST 393216);
* the long-history gather hiding PB.6L (PACKED_LONG_HIDE=on, call-time; the gate's env, i.e. the served configuration,
  sets it on, OV-142): its piece plan over every cover region whatever the items' length (gather_hide.Hide._long_items
  -> True; it turns on by itself only when an item outlasts an attention phase, ~262k at 4x2k) and its whole-grid
  index-key decodes whatever the rows (index_keys.DECODE_WIDE_ROWS -> 0). Where the engine runs it replaces the plan
  (gather_hide.Hide: eng wins), so the plan has its own run.

The chunk runs four times, each from the same golden state:
  ``def``     the gate's env with the default thresholds (diagnostic baseline: at 51200 the plain top-k, GH.1's plan);
  ``lf``      block top-k + gather engine (the deployment's path at ~1M), metrics err_lf_seg<k>_*;
  ``lf_blk``  block top-k, the engine and PB.6L off, metrics err_lf_seg<k>_blk_*; its block top-k calls are checked
              against the plain top-k of the same scores (tests/test_indexer_block_select.Checker: set equality up to
              512th-value ties; the other sides only count their calls: a host read inside a gather-hide region would
              wait on its running gathers);
  ``lf_long`` block top-k + PB.6L forced (the engine off), metrics err_lf_seg<k>_long_*.
Each forced path is asserted to have run (block-path calls == the eligible ring calls, > 0; the engine's chunk, its
pieces and regions; PB.6L's plan, its pieces, its key decodes), so a later threshold or structure change fails here
instead of passing on a silent fallback.

Diagnostics (recorded, not gated): per segment the max abs difference of the final hidden lf vs def, lf_blk vs def,
lf vs lf_blk and lf_long vs lf_blk (the engine and PB.6L move data: lf and lf_long vs lf_blk are byte-identical when
correct; known_issues DS41-576), and the first layer whose segment rows differ (the block top-k may differ from the
plain one at ties only; the tie rows are recorded, set mismatches asserted 0).

    BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_paths_forced_reference.py
(the gate's accuracy load: 40 layers, one load with the oracle, the determinism check and test_packed_reference.)
"""

from __future__ import annotations

import contextlib
import importlib
import os
import sys
import time

import pytest
import torch

from models.demos.common.bringup.core import metrics
from models.demos.common.bringup.reference.golden import Golden
from models.demos.common.bringup.testing import e2e_limits as E
from models.demos.common.bringup.testing.harness import device_timeout, mesh_parametrize, spec
from models.demos.common.bringup.testing.ladder import rel, sampled_rows
from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as _pc

_pc = importlib.reload(_pc)  # (the resident runner keeps helper modules of an earlier request: take this file's)
CHUNK = _pc.CHUNK
from models.demos.deepseek_v41_flash_d_p.tt.packed import ChunkDescriptor, Segment

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True
GOLDEN_RUNG = "s56320"
LENGTHS = (2048, 2048, 1600, 777)  # lane k's new tokens (test_packed_reference's)
SLOTS = (0, 1, 2, 3)


def _raise_max_seq(monkeypatch, need: int) -> None:
    """As test_packed_reference (DS41-279 / OV-61: the same max_seq in every packed accuracy test)."""
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import table_seq

    if table_seq(int(S.data["target"]["seq"]), CHUNK) < need:
        monkeypatch.setitem(S.data["target"], "seq", need)


def _mod(name: str):
    return importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{name}")


_SKIP_ATTRS = ("decoder", "kv_only", "_decoder_set", "skip_mode", "replay", "replay_rows", "last_rows")


def _every_layer(model) -> dict:
    """Every layer on every row (test_packed_reference's DECODER_SKIP=off) on the gate's load (DECODER_SKIP=decode).
    model.use_decoder_skip("off") drops the decoder lists only on a model LOADED with off (FIX.28); loaded with decode
    it keeps _decoder_set, and the packed layers refuse it (TtDS41Model.layer_packed). The load-time difference is host
    lists only (TtDS41Model._build_decoder), so the off load's values are set here (use_decoder_skip's off branch) and
    restored after: the held model is exactly as loaded again. Returns the saved values."""
    saved = {a: getattr(model, a) for a in _SKIP_ATTRS}
    if model.skip_mode != "off" or model._decoder_set:
        model.decoder, model.kv_only, model._decoder_set = [], frozenset(), frozenset()
        model.skip_mode, model.replay, model.replay_rows, model.last_rows = "off", False, 0, 0
        model.hold_history()
    return saved


def _restore_layers(model, saved: dict) -> None:
    for a, v in saved.items():
        setattr(model, a, v)
    model.hold_history()


SENT = 0xFFFFFFFF  # (topk_large_indices' empty id)


def _u32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int64) & 0xFFFFFFFF


def _rec(name: str, value, **kw) -> None:
    """metrics.record without F276's text tag (BRINGUP_POS_TOKENS): the tag is appended after the whole name, so a
    ``<metric>_limit`` would be recorded as ``<metric>_limit_t<text>`` while the gate looks up ``<metric>_t<text>_limit``,
    and a glob without a trailing * (err_lf_seg*_final_hidden) misses ``..._t<text>`` (DS41-577). This unit's text is
    fixed by its command (agentic_cc; the golden's own tokens here), so the bare names carry no ambiguity."""
    with _untagged():
        metrics.record(name, value, **kw)


@contextlib.contextmanager
def _untagged():
    """BRINGUP_POS_TOKENS unset inside (_rec; e2e_limits.check records ``<metric>_limit`` itself)."""
    old = os.environ.pop("BRINGUP_POS_TOKENS", None)
    try:
        yield
    finally:
        if old is not None:
            os.environ["BRINGUP_POS_TOKENS"] = old


def _final_rows(model, fin, desc, lane: int, n: int) -> torch.Tensor:
    """The final norm's rows of lane ``lane`` (OWN_ROWS): through the glued chunk's segment offsets where the chunk ran
    glued (PB.9G, as packed_common.boundary_rows does for the layer outputs; packed_common.lane_rows' lane-to-chip
    map is the unglued one), else lane_rows."""
    from models.demos.deepseek_v41_flash_d_p.tt.packed_device import as_run_desc, seg_index

    rd = as_run_desc(desc, model.mesh)
    if getattr(rd, "glued", False):
        return _pc.model_rows(model, fin, rd.lane_off(seg_index(desc, lane)), n)
    return _pc.lane_rows(model, fin, desc, lane, n)


class _RowChecker:
    """BSEL_CHECK on lf_blk: tests/test_indexer_block_select.Checker's comparison (the plain top-k of the same scores;
    set equality up to 512th-value ties; a chip's scores read only where a row differs) over the chunk's REAL query
    rows only: the packed chunk's padding rows (lanes 2 and 3 are 1600 and 777 tokens) score garbage queries, where
    any two top-k ops may legitimately disagree; their differences are counted apart (``pad_rows_differ``).
    ``valid(per)`` -> bool [chips, per]: whether a chip's row is a segment's token (OWN_ROWS, chip-linear)."""

    def __init__(self, valid):
        self.on, self.valid, self.mask = False, valid, None
        self.acc = dict(mismatches=0, tie_rows=0, rows=0, calls=0, pad_rows_differ=0)

    def __call__(self, ix, logits, out, keys_vl):
        import ttnn

        if not self.on:
            return
        IX = sys.modules[type(ix).__module__]
        vl = dict(valid_length=int(keys_vl)) if isinstance(keys_vl, int) else dict(valid_length_tensor=keys_vl)
        plain = IX.topk_large_indices(logits, k=ix.topk, **vl)
        acc = self.acc
        acc["calls"] += 1
        mine_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(out)]
        plain_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(plain)]
        ttnn.deallocate(plain)
        if self.mask is None:
            self.mask = self.valid(mine_c[0].shape[0])
        chips = ttnn.get_device_tensors(logits)
        for c, (mine, pl) in enumerate(zip(mine_c, plain_c)):
            scores = None
            for r in range(mine.shape[0]):
                a, b = mine[r], pl[r]
                ka, kb = a != SENT, b != SENT
                sa, sb = set(a[ka].tolist()), set(b[kb].tolist())
                if not bool(self.mask[c, r]):
                    acc["pad_rows_differ"] += int(sa != sb)
                    continue
                acc["rows"] += 1
                if sa == sb:
                    continue
                if scores is None:  # (this chip's scores, once)
                    scores = ttnn.to_torch(chips[c]).reshape(mine.shape[0], -1).float()
                va = torch.sort(scores[r, a[ka]], descending=True).values
                vb = torch.sort(scores[r, b[kb]], descending=True).values
                if va.shape == vb.shape and torch.equal(va, vb):
                    acc["tie_rows"] += 1
                else:
                    acc["mismatches"] += len(sa ^ sb)

    def collect(self) -> dict:
        return dict(self.acc)


class _Count:
    """BSEL_CHECK on the engine side: counts the block top-k calls (no device op, no host read)."""

    def __init__(self):
        self.on, self.calls = False, 0

    def __call__(self, ix, logits, out, keys_vl):
        if self.on:
            self.calls += 1


@mesh_parametrize(timeout_s=3600)
def test_long_paths_forced_reference(mesh_device, monkeypatch):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tt.attention import prefill_end

    run_chunk = _mod("packed_device").run_chunk
    IX = _mod("indexer")
    GH = _mod("gather_hide")
    GE = _mod("gather_engine")

    t_unit = time.time()
    assert int(S.data["target"]["chunk"]) == CHUNK, "run with BRINGUP_CHUNK=8192 (the load's chunk)"
    g = Golden.for_rung(S, GOLDEN_RUNG)
    layers = [i for i in S.layers() if i in g.layers]
    assert layers == list(range(S.num_layers)), f"needs every layer (final norm, top-5): {layers}"
    gchunk, seq = g.chunk, g.seq
    last_c = seq // gchunk - 1
    g0 = last_c * gchunk  # 51200
    max_seq = g0 + CHUNK
    _raise_max_seq(monkeypatch, max_seq)
    model = S.hooks().device_model(mesh_device, S, layers, lm_head=False)
    assert model.chunk == CHUNK, model.chunk
    tokens = g.tokens()
    segs = [Segment(SLOTS[k], g0, g0 + n) for k, n in enumerate(LENGTHS)]
    desc = ChunkDescriptor.packed(CHUNK, segs)
    ids = desc.pack_ids([tokens[g0 : g0 + n] for n in LENGTHS])
    runs = [max(0, prefill_end(s.end) - s.start) for s in segs]
    head_w = getattr(model, "head_w", None)
    if head_w is None:
        head_w = model.ck.weight("head.weight", torch.float32)

    # (DS41-311: the held model's indexers may be instances of a class of an earlier module object than sys.modules'
    # after an in-place reload: their hooks are their own module's globals; set both)
    ixs = {i: b.indexer for i, b in model.blocks.items() if getattr(b, "indexer", None) is not None}
    assert ixs, "no indexer layer"
    gl = [type(next(iter(ixs.values()))).block_topk.__globals__, vars(IX)]
    gl = list({id(d): d for d in gl}.values())

    # every use_block_select decision of the glued ring (packed_glued's call site): (eligible, taken)
    decisions = []

    def _wrap(orig, glb):
        def use_block_select(ix, kv_len, t, packed=False):
            got = orig(ix, kv_len, t, packed=packed)
            if sys._getframe(1).f_code.co_filename.endswith("packed_glued.py"):
                elig = (
                    glb["block_select_on"]()
                    and bool(getattr(ix, "bsel_ok", False))
                    and glb["bsel_blocks"](t) >= ix.topk
                    and glb["two_level_fits"](t, ix.topk)
                )
                decisions.append((bool(elig), bool(got), int(t), int(kv_len)))
            return got

        return use_block_select

    for d in gl:
        monkeypatch.setitem(d, "use_block_select", _wrap(d["use_block_select"], d))

    def run(tag: str):
        """The chunk from the golden state at g0 -> per-segment error trail, final hidden rows, row captures."""
        states = []
        for _ in LENGTHS:
            st = model.new_state(max_seq)
            for i in layers:
                st.load_prefix(i, g.state(i, at=g0), g0)
            st.load_tokens(tokens[:g0])
            states.append(st)
        trail = {k: {} for k in range(len(segs))}
        hidden, cap = {}, _pc.Capture()

        def on_layer(i, h):
            want = g.layer(last_c, i)["out"].float()
            for k, n in enumerate(runs):
                rows = _pc.boundary_rows(model, h, desc, k, n)
                trail[k][i] = rel(rows, want[:n])
                cap.add((k, i), rows)
            if i == layers[-1]:
                fin = model.final_norm(h)
                for k, n in enumerate(runs):
                    hidden[k] = _final_rows(model, fin, desc, k, n)
                model.free(fin)

        t0 = time.time()
        with _pc.packed("on"):
            run_chunk(model, desc, ids, states, layers, on_layer=on_layer)
        model.sync()
        dt = time.time() - t0
        print(f"[{tag}] packed chunk [{g0}, {g0 + CHUNK}) lanes {LENGTHS}: {dt:.1f} s")
        for st in states:
            st.free()
        return trail, hidden, cap, dt

    def stats():
        return (dict(GH.STATS),)

    def delta(a: dict, b: dict) -> dict:
        return {k: int(b.get(k, 0)) - int(a.get(k, 0)) for k in set(a) | set(b)}

    long_calls, items_force = [0], [None]
    orig_long_plan, orig_long_items = GH.Hide._long_plan, GH.Hide._long_items

    def _long_plan(self):
        long_calls[0] += 1
        return orig_long_plan(self)

    def _long_items(self):  # (lf_long: True whatever the items' length)
        return orig_long_items(self) if items_force[0] is None else bool(items_force[0])

    monkeypatch.setattr(GH.Hide, "_long_plan", _long_plan)
    monkeypatch.setattr(GH.Hide, "_long_items", _long_items)
    IK = _mod("index_keys")
    dec_calls = dict(n=0, wide=0)
    orig_decode = IK._decode

    def _decode(cache, buf, lo, hi):  # (the index-key decodes outside a batched block; PB.6L's grid choice)
        if hi > lo and IK._PENDING is None:
            dec_calls["n"] += 1
            dec_calls["wide"] += int(_pc.settings.get("PACKED_LONG_HIDE") == "on" and hi - lo >= IK.DECODE_WIDE_ROWS)
        return orig_decode(cache, buf, lo, hi)

    monkeypatch.setitem(vars(IK), "_decode", _decode)

    def long_off():
        return _pc.switch("PACKED_LONG_HIDE", "off")

    counter = _Count()

    def valid(per: int) -> torch.Tensor:
        """bool [chips, per]: a segment's token rows (the glued chunk's offsets, else the lane's chips)."""
        from models.demos.deepseek_v41_flash_d_p.tt.packed_device import as_run_desc, seg_index

        sp, tp = tuple(model.mesh.shape)
        m = torch.zeros(sp * tp, per, dtype=torch.bool)
        with _pc.packed("on"):
            rd = as_run_desc(desc, model.mesh)
            for k, n in enumerate(LENGTHS):
                if getattr(rd, "glued", False):
                    off = rd.lane_off(seg_index(desc, k))
                    rows = [(x // per, x % per) for x in range(off, off + n)]
                else:
                    chips = desc.lane_chips(sp, tp)[k]
                    rows = [(chips[x // per], x % per) for x in range(n)]
                for q, r in rows:
                    m[q, r] = True
        return m

    checker = _RowChecker(valid)
    skip0 = _every_layer(model)  # (restored in the finally below)
    try:
        # ---- def: the gate's env, the default thresholds (diagnostic baseline)
        s0 = stats()
        out_def = run("def")
        s1 = stats()
        d_def = delta(s0[0], s1[0])
        dec_def = list(decisions)
        decisions.clear()
        long_def = long_calls[0]
        print(f"[def] gather_hide {d_def}; long plan {long_def}; block taken {sum(t for _, t, _, _ in dec_def)}")

        # ---- lf: block top-k + gather engine
        for d in gl:
            d["BSEL_CHECK"][0] = counter
        long_calls[0] = 0
        with contextlib.ExitStack() as forced:
            for d in gl:
                forced.enter_context(d["force_block_select"](True))
            forced.enter_context(_pc.switch("GATHER_ENGINE_ALWAYS", "on"))
            forced.enter_context(long_off())  # (the engine replaces PB.6L's plan where it runs: lf_long has its own)
            counter.on = True
            s0 = stats()
            out_lf = run("lf")
            s1 = stats()
            counter.on = False
        plan_lf = dict(GH.LAST_PLAN)
        n_lf_calls = counter.calls
        d_lf = delta(s0[0], s1[0])
        dec_lf = list(decisions)
        decisions.clear()
        long_lf = long_calls[0]

        # ---- lf_blk: block top-k (checked vs the plain top-k), the engine off
        for d in gl:
            d["BSEL_CHECK"][0] = checker
        long_calls[0] = 0
        with contextlib.ExitStack() as forced:
            for d in gl:
                forced.enter_context(d["force_block_select"](True))
            forced.enter_context(GE.force(False))
            forced.enter_context(long_off())
            checker.on = True
            s0 = stats()
            out_ll = run("lf_blk")
            s1 = stats()
            checker.on = False
        d_ll = delta(s0[0], s1[0])
        dec_ll = list(decisions)
        decisions.clear()
        long_ll = long_calls[0]
        chk = checker.collect()

        # ---- lf_long: block top-k + PB.6L forced (its plan whatever the length, its wide decodes whatever the rows)
        for d in gl:
            d["BSEL_CHECK"][0] = counter
        long_calls[0] = 0
        counter.calls = 0
        for k in dec_calls:
            dec_calls[k] = 0
        wide0 = IK.DECODE_WIDE_ROWS
        with contextlib.ExitStack() as forced:
            for d in gl:
                forced.enter_context(d["force_block_select"](True))
            forced.enter_context(GE.force(False))
            forced.enter_context(_pc.switch("PACKED_LONG_HIDE", "on"))
            items_force[0] = True
            IK.DECODE_WIDE_ROWS = 0
            counter.on = True
            s0 = stats()
            try:
                out_lg = run("lf_long")
            finally:
                items_force[0] = None
                IK.DECODE_WIDE_ROWS = wide0
                counter.on = False
            s1 = stats()
        plan_lg = dict(GH.LAST_PLAN)
        d_lg = delta(s0[0], s1[0])
        dec_lg = list(decisions)
        decisions.clear()
        long_lg = long_calls[0]
        calls_lg = counter.calls
        kdec_lg = dict(dec_calls)
    finally:
        for d in gl:
            d["BSEL_CHECK"][0] = None
        monkeypatch.undo()
        _restore_layers(model, skip0)

    # ---- the accuracy metrics (test_packed_reference's limits, rung ``last``)
    drift = E.load(g.dir, "last")
    gm = g.model(last_c)
    srows = sampled_rows(gchunk)
    failed = []
    untagged = contextlib.ExitStack()  # (E.check's own <metric>_limit records: DS41-577)
    untagged.enter_context(_untagged())
    for out, sfx in ((out_lf, ""), (out_ll, "_blk"), (out_lg, "_long")):
        trail, hidden = out[0], out[1]
        for k, n in enumerate(runs):
            seg = f"lf_seg{k}{sfx}"
            for i in layers:
                name = f"err_{seg}_layer_L{i:02d}"
                _rec(name, trail[k][i])
                _rec(name + "_limit", E.err_limit(drift, f"layer_L{i:02d}"))
                E.check(drift, f"layer_L{i:02d}", name, trail[k][i], failed)
            fin = hidden[k]
            e = rel(fin, gm["final_norm"][:n])
            _rec(f"err_{seg}_final_hidden", e)
            _rec(f"err_{seg}_final_hidden_limit", E.err_limit(drift, "final_hidden"))
            E.check(drift, "final_hidden", f"err_{seg}_final_hidden", e, failed)
            rows = srows[srows < n]
            lg = torch.nn.functional.linear(fin[rows], head_w).float()
            tt5 = lg.topk(5, dim=-1).indices
            gtop = gm["top32_ids"][rows].long()
            top5 = (tt5 == gtop[:, :1]).any(-1).float().mean().item()
            top1 = (tt5[:, 0] == gtop[:, 0]).float().mean().item()
            _rec(f"top5_overlap_{seg}", top5)
            _rec(f"top5_overlap_{seg}_limit", E.overlap_limit(drift, "top5"))
            _rec(f"top1_match_{seg}", top1)
            E.check(drift, "top5", f"top5_overlap_{seg}", top5, failed)
            print(f"{seg} ({n} rows): final rel {e:.5f} top5 {top5:.4f} top1 {top1:.4f} ({len(rows)} sampled rows)")
    del head_w
    untagged.close()

    # ---- diagnostics: forced vs default, engine vs no engine (not gated)
    def first_diff(a, b, k):
        for i in layers:
            if a[2].dig.get((k, i)) != b[2].dig.get((k, i)):
                return i
        return -1

    for name, a, b in (
        ("lf_vs_def", out_lf, out_def),
        ("blk_vs_def", out_ll, out_def),
        ("lf_vs_blk", out_lf, out_ll),
        ("long_vs_blk", out_lg, out_ll),
    ):
        for k in range(len(segs)):
            d = float((a[1][k] - b[1][k]).abs().max())
            fl = first_diff(a, b, k)
            _rec(f"lf_diag_final_maxabs_{name}_seg{k}", d)
            _rec(f"lf_diag_first_layer_{name}_seg{k}", fl)
            print(f"diag {name} seg{k}: final hidden max abs diff {d:.3e}, first differing layer {fl}")
    for tag, out in (("def", out_def), ("lf", out_lf), ("blk", out_ll), ("long", out_lg)):
        _rec(f"lf_chunk_s_{tag}", round(out[3], 1))

    # ---- proofs that every forced path ran
    n_lf = sum(t for _, t, _, _ in dec_lf)
    n_ll = sum(t for _, t, _, _ in dec_ll)
    _rec("lf_block_decisions_eligible", sum(e for e, _, _, _ in dec_lf))
    _rec("lf_block_calls_engine", n_lf_calls)
    _rec("lf_block_calls_blk", chk["calls"])
    _rec("lf_block_calls_default", sum(t for _, t, _, _ in dec_def))
    _rec("lf_block_tie_rows", chk["tie_rows"])
    _rec("lf_block_rows", chk["rows"])
    _rec("lf_block_set_mismatches", chk["mismatches"])
    _rec("lf_block_pad_rows_differ", chk["pad_rows_differ"])
    _rec("lf_engine_chunks", d_lf.get("engine_chunks", 0))
    _rec("lf_engine_pieces", int(plan_lf.get("pieces", 0) or 0))
    _rec("lf_engine_sources", len(plan_lf.get("engine", ()) or ()))
    _rec("lf_engine_regions", d_lf.get("regions", 0))
    _rec("lf_long_plan_calls_def", long_def)
    _rec("lf_long_plan_calls_off", long_lf + long_ll)
    _rec("lf_long_plan_calls", long_lg)
    _rec("lf_long_pieces", d_lg.get("prefetch", 0) + d_lg.get("flushed", 0))
    _rec("lf_long_regions", d_lg.get("regions", 0))
    _rec("lf_long_plan_regions", len(plan_lg.get("regions", {}) or {}))
    _rec("lf_long_key_decodes", kdec_lg)
    _rec("lf_block_calls_long", calls_lg)
    _rec("lf_blk_regions", d_ll.get("regions", 0))
    _rec("lf_blk_engine_chunks", d_ll.get("engine_chunks", 0))
    print(
        f"[lf] block {n_lf_calls} calls / {n_lf} taken of {len(dec_lf)} decisions; gather_hide {d_lf}; "
        f"engine plan pieces {plan_lf.get('pieces')} sources {plan_lf.get('engine')}"
    )
    print(
        f"[lf_blk] block {chk}; taken {n_ll} of {len(dec_ll)}; gather_hide {d_ll}; PB.6L plan calls "
        f"def {long_def} lf {long_lf} blk {long_ll}"
    )
    print(
        f"[lf_long] block {calls_lg} calls of {len(dec_lg)} decisions; PB.6L plan {long_lg}; gather_hide {d_lg}; "
        f"key decodes {kdec_lg}; plan regions {plan_lg.get('regions')} unplaced {plan_lg.get('unplaced')}"
    )
    _rec("lf_unit_s", round(time.time() - t_unit, 1))

    for tag, dec, calls in (
        ("lf", dec_lf, n_lf_calls),
        ("lf_blk", dec_ll, chk["calls"]),
        ("lf_long", dec_lg, calls_lg),
    ):
        assert dec, f"[{tag}] no glued ring indexer call (packed_glued's use_block_select never called)"
        missed = [x for x in dec if x[0] and not x[1]]
        assert not missed, f"[{tag}] eligible indexer calls not on the block path: {missed}"
        taken = sum(t for _, t, _, _ in dec)
        assert taken > 0, f"[{tag}] no indexer call fits main's two-level width: {dec}"
        assert calls == taken, f"[{tag}] block top-k ran {calls} times, {taken} ring calls chose it"
    assert d_lf.get("engine_chunks", 0) == 1, f"[lf] the gather engine did not take the chunk: {d_lf}"
    assert int(plan_lf.get("pieces", 0) or 0) > 0, f"[lf] the engine's table has no piece: {plan_lf}"
    assert d_lf.get("regions", 0) > 0, f"[lf] no gather-hide region: {d_lf}"
    assert long_lf == long_ll == 0, f"PB.6L's plan ran though PACKED_LONG_HIDE is off (lf {long_lf}, lf_blk {long_ll})"
    assert long_lg > 0, "[lf_long] PB.6L's piece plan did not run though forced"
    assert d_lg.get("prefetch", 0) + d_lg.get("flushed", 0) > 0, f"[lf_long] PB.6L gathered no piece: {d_lg}"
    assert d_lg.get("engine_chunks", 0) == 0, f"[lf_long] the engine ran though forced off: {d_lg}"
    assert d_ll.get("engine_chunks", 0) == 0, f"[lf_blk] the engine ran though forced off: {d_ll}"
    assert chk["rows"] > 0, chk
    assert chk["mismatches"] == 0, f"block top-k: {chk['mismatches']} ids outside the plain top-k beyond ties"
    assert not failed, "\n".join(failed)
