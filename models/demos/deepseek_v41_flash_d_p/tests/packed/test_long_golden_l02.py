# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GL.1 (OWNER 2026-12-16): layers 0-2 over a REAL long history against the full-precision CPU golden.

The golden (spec ladder rung ``s524288_l02``, made by results/GL.1_golden.sh; ``LG_RUNG`` picks another of the same
form, e.g. the smoke ``s16384_l02`` or a later 1M rung) holds layers 0, 1, 2 over the agentic_cc text (real tokens, never
repeated) in 8192-token chunks: the last chunk's layer outputs, every state at the end (window rings, layer 2's
compressed KV, index keys and top-k ids over every position) and the fixed-size states' snapshot before the last chunk
(``state_snapshots``: 516096 at 512k). Layer 2 is the first KV / index source, so its block top-k, the history sends
(the gather engine) and the sparse attention over the whole history are the paths checked.

GL.5 (OWNER 2026-12-16, bringup SKILL.md 'Standing test-cost rules'): the ONE-CHUNK form, the ladder's ``last`` rung
method (testing/ladder.run_ladder, prefix_from_golden):
    LG_BUILD=last (default)  the golden's state before the last chunk (state.load_prefix: the fixed-size states from
                     the snapshot at (n_chunks - 1) x chunk, the growing ones (compressed KV, index keys, top-k ids)
                     sliced to it; the slot's id history for the engram tails) loaded into the device caches, then the
                     last chunk only, layers 0-2 only (the layers the golden holds and the prefix was loaded for)
    LG_BUILD=full    opt-in, a deliberate check of the device's own history build: every chunk from 0 on the device,
                     every held layer (GL.3's form, ~11 min at 512k)
On the gate's shared load (GL.3, OV-151 / F283: one model load per gate: the spec's layers, the same request as the
determinism unit's, BATCH_SHARED); each chunk as DECODER_SKIP=decode serves a prefill (state.note_tokens,
begin_chunk(last=False), embed, model.layer); only layers 0-2 are compared:
    err_layer_L00..L02   rel L2 of the last chunk's layer outputs vs the golden (gated, each with <metric>_limit)
    err_state_<name>_L0i every state over every position (testing/ladder.check_states, as the ladder's last rung: float
                         states rel L2, the top-k ids by their missed fraction), each with its limit
    lg_chunk_err_<name>_L0i  every state over the last chunk's own rows (OV-152: the device's computation; over
                         every position the loaded prefix dilutes them ~64x): the growing states (compressed KV, index
                         keys, top-k ids) on the chunk's rows, the fixed-size ones in full, gated, each with its limit
                         from the official golden's drift on the same rows (lg_chunk_official_<name>_L0i; _chunk_check)
every limit = calib x the official reference's drift on the same comparison (drift-<rung>.json; testing/e2e_limits,
F128 / F134 / F135), never a fixed bar.

The long-history paths must have run (asserted, recorded):
    LG_PATHS=forced (default)  the block top-k on every eligible indexer call (indexer.force_block_select(True)) and the
                     gather engine at every history (GATHER_ENGINE_ALWAYS=on): at 512k the shipped thresholds choose
                     neither on the single path until the very end (DS41-589), so the test forces them
    LG_PATHS=served  the gate's environment as is (at 1M the thresholds choose both: asserted where due)
The last chunk's block top-k calls are verified against the plain top-k of the same scores on the device (BSEL_CHECK:
set equality up to 512th-value ties; mismatches must be 0); earlier chunks (LG_BUILD=full) only count theirs.
Metrics: lg_block_topk_calls, lg_plain_topk_calls, lg_engine_chunks, lg_history_chunks, lg_paths_on (1 = every path
due ran), lg_bsel_{calls,rows,tie_rows,mismatches}, lg_prefix_load_seconds, lg_state_read_seconds, lg_prefill_seconds,
lg_chunk_seconds_max, lg_unit_seconds (after the load), model_load_s.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "BRINGUP_CHUNK=8192 <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
         models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_golden_l02.py"
(the gate's one load: the spec's layers at the 8192 chunk; LG_BUILD=full in front for the 64-chunk build.)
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
from models.demos.common.bringup.testing.ladder import check_states, rel

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True
BATCH_ITEM_VARS = ("LG_RUNG", "LG_PATHS", "LG_BUILD")
BATCH_MAX_SEQ = 524288  # the rung's history (core/batch.SEQ_MARK: one line)
RUNG = os.environ.get("LG_RUNG", "s524288_l02")
PATHS = os.environ.get("LG_PATHS", "forced")
BUILD = os.environ.get("LG_BUILD", "last")
LAYERS = [0, 1, 2]
SENT = 0xFFFFFFFF


def _mod(name: str):
    return importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{name}")


def _u32(t):
    return t.to(torch.int64) & 0xFFFFFFFF


class _Bsel:
    """BSEL_CHECK: counts every block top-k call; with ``verify`` on (the last chunk only, the standing rule: per-call
    verifications on a few calls) the plain top-k of the same scores beside it on the device (the off path's op, on the
    same grid), both id lists read at once and a chip's scores read only where one of its rows' sets differ
    (tests/test_indexer_block_select.Checker's comparison): equal sets, 512th-value ties (the sorted scores of the two
    sets equal) or mismatches (ids outside the other set: must be 0)."""

    def __init__(self):
        self.calls, self.verify = 0, False
        self.acc = dict(calls=0, rows=0, tie_rows=0, mismatches=0)

    def __call__(self, ix, logits, out, keys_vl):
        self.calls += 1
        if not self.verify:
            return
        import ttnn

        IX = sys.modules[type(ix).__module__]  # (DS41-311: the held indexer's own module)
        vl = dict(valid_length=int(keys_vl)) if isinstance(keys_vl, int) else dict(valid_length_tensor=keys_vl)
        plain = IX.topk_large_indices(logits, k=ix.topk, **vl)
        acc = self.acc
        acc["calls"] += 1
        mine_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(out)]
        plain_c = [_u32(ttnn.to_torch(d).reshape(-1, d.shape[-1])) for d in ttnn.get_device_tensors(plain)]
        ttnn.deallocate(plain)
        chips = ttnn.get_device_tensors(logits)
        for c, (mine, pl) in enumerate(zip(mine_c, plain_c)):
            scores = None
            for r in range(mine.shape[0]):
                a, b = mine[r], pl[r]
                acc["rows"] += 1
                if torch.equal(a, b):
                    continue
                ka, kb = a != SENT, b != SENT
                sa, sb = set(a[ka].tolist()), set(b[kb].tolist())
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


@mesh_parametrize(timeout_s=7200)
def test_long_golden_l02(mesh_device, monkeypatch, request):
    if mesh_device is None:
        pytest.skip("device test")
    assert PATHS in ("forced", "served"), PATHS
    assert BUILD in ("last", "full"), BUILD
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as PCM

    IX, SG = _mod("indexer"), _mod("single_gather")
    g = Golden.for_rung(S, RUNG)
    assert g.layers == LAYERS, f"golden {g.dir} holds layers {g.layers}, not {LAYERS}"
    assert g.manifest.get("text_name"), f"golden {g.dir}: not a long-text rung (no text_name)"
    seq, chunk, last = g.seq, g.chunk, g.n_chunks - 1
    assert int(S.data["target"]["chunk"]) == chunk, f"run with BRINGUP_CHUNK={chunk} (the golden's chunk)"
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import table_seq

    if table_seq(int(S.data["target"]["seq"]), chunk) < seq:  # (DS41-279: the load's tables reach the history)
        monkeypatch.setitem(S.data["target"], "seq", seq)
    # GL.3 (OV-151, F283): the gate's one load, the determinism unit's request (every spec layer; under
    # DECODER_SKIP=decode its executed layers), never a model of layers 0-2 of its own
    model = S.hooks().device_model(mesh_device, S, list(S.layers()), lm_head=False)
    held = list(getattr(model, "layers", S.layers()))
    assert set(LAYERS) <= set(held), f"the shared model holds layers {held}, not {LAYERS}"
    metrics.record("model_load_s", round(getattr(model, "load_seconds", 0.0), 1))
    assert getattr(model, "chunk", chunk) == chunk, f"the held model's chunk is {model.chunk}, not {chunk}"
    assert seq <= model.max_seq, f"the load's tables reach {model.max_seq} < {seq}"
    t_unit = time.time()
    first = 0 if BUILD == "full" else last
    p0 = first * chunk
    run_layers = held if BUILD == "full" else LAYERS  # (last: the layers whose state the golden's prefix sets)

    # the indexer calls' block top-k decisions and calls (DS41-311: the held indexers' module globals and sys.modules')
    ixs = [model.blocks[i].indexer for i in LAYERS if getattr(model.blocks[i], "indexer", None) is not None]
    assert ixs, "no indexer layer among layers 0-2"
    gl = list({id(d): d for d in [type(ixs[0]).block_topk.__globals__, vars(IX)]}.values())
    decisions = []

    def _wrap(orig, glb):
        def use_block_select(ix, kv_len, t, packed=False):
            got = orig(ix, kv_len, t, packed=packed)
            if sys._getframe(1).f_code.co_filename.endswith(("packed_glued.py", "indexer.py")):
                elig = bool(
                    glb["block_select_on"]()
                    and getattr(ix, "bsel_ok", False)
                    and glb["bsel_blocks"](t) >= ix.topk
                    and glb["two_level_fits"](t, ix.topk)
                )
                due = elig and int(kv_len) >= glb["bsel_min"](packed)
                decisions.append(dict(got=bool(got), elig=elig, due=bool(due), kv=int(kv_len)))
            return got

        return use_block_select

    bsel = _Bsel()
    for d in gl:
        monkeypatch.setitem(d, "use_block_select", _wrap(d["use_block_select"], d))
    # BSEL_CHECK is a one-slot list (tt/indexer.py): set in place, restored after (monkeypatch.setitem needs a dict)
    for chk in {id(d["BSEL_CHECK"]): d["BSEL_CHECK"] for d in gl}.values():
        request.addfinalizer(lambda chk=chk, old=chk[0]: chk.__setitem__(0, old))
        chk[0] = bsel

    tokens = g.tokens()
    assert tokens.numel() == seq
    state = model.new_state(seq)
    if hasattr(model, "steady_state"):
        model.steady_state(None)
    t0 = time.time()
    if first:  # the ladder's last rung: the golden's state before the last chunk into the device caches
        for i in LAYERS:
            state.load_prefix(i, g.state(i, at=p0), p0)
        state.ensure_history()[:p0] = tokens[:p0]  # (the slot's id history: note_tokens' engram tails, as served)
        model.sync()
    t_prefix = time.time() - t0
    metrics.record("lg_prefix_load_seconds", round(t_prefix, 2))
    trail, times = {}, []
    sg0 = int(SG.STATS.get("chunks", 0))
    with contextlib.ExitStack() as st:
        if PATHS == "forced":
            for d in gl:
                st.enter_context(d["force_block_select"](True))
            st.enter_context(PCM.switch("GATHER_ENGINE_ALWAYS", "on"))
        for c in range(first, g.n_chunks):
            s0, end = c * chunk, (c + 1) * chunk
            ids = tokens[s0:end].long()
            if c == last:
                decisions.clear()  # (the last chunk's decisions: the paths asserted on the chunk the golden judges)
                bsel.calls, bsel.verify = 0, True
            t0 = time.time()
            state.note_tokens(ids, s0, end)
            model.begin_chunk(ids, s0, last=False)
            h = model.embed(ids)
            for i in run_layers:
                h2 = model.layer(i, h, s0, state, end)
                model.free(h)
                h = h2
                if c == last and i in LAYERS:
                    trail[i] = model.to_host(h).float()
            model.free(h)
            model.sync()
            times.append(time.time() - t0)
            if c % 8 == 0 or c == last:
                print(f"chunk {c} [{s0}, {end}) {times[-1]:.2f} s; block top-k calls {bsel.calls}", flush=True)
        bsel.verify = False
        # (the sources of the held layers this chunk did not run: their engine slots drained now, before the state
        # is read and freed; the model's own module, DS41-311)
        sys.modules[type(model).__module__].single_gather.finish()
        model.sync()
    engine = int(SG.STATS.get("chunks", 0)) - sg0
    metrics.record("lg_prefill_seconds", round(sum(times), 2))
    metrics.record("lg_chunk_seconds_max", round(max(times), 3))

    # ---- which long-history paths ran (on the last chunk; the engine on every chunk run with a history)
    hist_chunks = sum(1 for c in range(first, g.n_chunks) if c > 0)
    taken = sum(x["got"] for x in decisions)
    due = sum(x["due"] for x in decisions)
    why = []
    if PATHS == "forced":
        if not taken or any(x["elig"] and not x["got"] for x in decisions):
            why.append(f"the forced block top-k: {taken} of {len(decisions)} decisions took it: {decisions[:3]}")
        if engine < hist_chunks:  # (every chunk with a history; chunk 0 has none)
            why.append(f"the forced gather engine took {engine} of {hist_chunks} chunks with a history")
    else:
        if any(x["due"] and not x["got"] for x in decisions):
            why.append(f"the block top-k was due on {due} calls, taken on {taken}")
    if bsel.calls != taken:
        why.append(f"{bsel.calls} block top-k calls on the last chunk, {taken} decisions took it")
    if taken and bsel.acc["calls"] != taken:
        why.append(f"{bsel.acc['calls']} of {taken} block top-k calls verified")
    paths_on = int(not why)
    metrics.record("lg_block_topk_calls", bsel.calls)
    metrics.record("lg_plain_topk_calls", len(decisions) - taken)
    metrics.record("lg_engine_chunks", engine)
    metrics.record("lg_history_chunks", hist_chunks)
    metrics.record("lg_paths_on", paths_on, why="; ".join(why)[:500])
    for k, v in bsel.acc.items():
        metrics.record(f"lg_bsel_{k}", v)
    print(
        f"{RUNG} ({PATHS}, {BUILD}): last chunk block top-k {bsel.calls} calls ({taken} of {len(decisions)} decisions, "
        f"due {due}); verified vs the plain top-k {bsel.acc}; gather engine {engine} of {hist_chunks} chunks; "
        f"prefix load {t_prefix:.1f} s, chunks {sum(times):.1f} s",
        flush=True,
    )

    # ---- vs the golden: the last chunk's layer outputs, every state over every position
    drift = E.load(g.dir, RUNG)
    failed = []
    if bsel.acc["mismatches"]:
        failed.append(f"the block top-k is not the plain top-k up to ties: {bsel.acc}")
    for i in LAYERS:
        want = g.layer(last, i)["out"].float()
        e = rel(trail[i], want)
        metrics.record(f"pcc_layer_L{i:02d}", metrics.pcc(trail[i], want))
        metrics.record(f"err_layer_L{i:02d}", e)
        E.check(drift, f"layer_L{i:02d}", f"err_layer_L{i:02d}", e, failed)
        print(f"layer {i}: rel {e:.6f} (limit {E.err_limit(drift, f'layer_L{i:02d}'):.6f})", flush=True)
    # every state read back once (the state has no row-range read; check_states and the chunk's rows share it)
    t0 = time.time()
    got = {i: state.to_torch(i, seq) for i in LAYERS}
    state.free()
    metrics.record("lg_state_read_seconds", round(time.time() - t0, 2))
    check_states(_Read(got), g, LAYERS, seq, drift, failed, S.get("tests.waivers"))
    # OV-152: the last chunk's own rows, gated (over every position the loaded prefix dilutes them ~64x)
    _chunk_check(got, g, seq, last * chunk, failed)
    metrics.record("lg_unit_seconds", round(time.time() - t_unit, 1))
    assert paths_on, "; ".join(why)
    assert not failed, "\n".join(failed)


class _Read:
    """The read-back states as check_states reads a state (``to_torch(layer, length)``)."""

    def __init__(self, got: dict):
        self.got = got

    def to_torch(self, layer: int, length: int) -> dict:
        return self.got[layer]


def _chunk_check(got: dict, g: Golden, seq: int, pl: int, failed: list) -> None:
    """OV-152 (gated): every state over the last chunk's own rows, the device vs the native golden:
    lg_chunk_err_<name>_L0i, the growing states (compressed KV, index keys, top-k ids) over the rows of positions
    [pl, seq) along their position axis, the fixed-size ones (window ring, engram tail, compressor partial) in full;
    float states rel L2, the top-k ids / engram tail by the missed fraction (check_states' metrics). Each limit
    (lg_chunk_err_<name>_L0i_limit) = calib x max(the official reference's drift on the same rows, one rounding / one
    miss): the official golden of the same rung (``<rung dir>-official``, generate_golden --numerics official: the
    drift file's own source at 512k, GL.1) against the native one, by drift.py's entries (_float_entry: rel and the
    one-rounding floor of the dtype the official golden stores; _overlap_res: one miss), lg_chunk_official_<name>_L0i.
    No official golden of the rung: failed (no fallback bar, F128)."""
    from models.demos.common.bringup.reference.drift import _float_entry, _overlap_res
    from models.demos.common.bringup.reference.golden import OFFICIAL_SUFFIX
    from models.demos.common.bringup.testing.ladder import index_overlap

    od = g.dir.with_name(g.dir.name + OFFICIAL_SUFFIX)
    if not (od / "manifest.json").exists():
        failed.append(f"no official golden {od}: the chunk rows' limits have no source (F128)")
        return
    off = Golden(od)
    m = off.manifest
    if (
        m.get("numerics") != "official"
        or (m.get("seq"), m.get("chunk")) != (g.seq, g.chunk)
        or not set(LAYERS) <= set(m.get("layers") or [])
        or not bool((off.tokens() == g.tokens()).all())
    ):
        failed.append(f"{od} is not this rung's official run (numerics / seq / chunk / layers / tokens)")
        return
    for i in LAYERS:
        ost = off.state(i)
        for name, want in g.state(i).items():
            o = got[i][name]
            o = o.reshape(want.shape) if o.numel() == want.numel() else o
            ow = ost[name].reshape(want.shape)
            if name not in g.state_fixed and want.dim() >= 2:  # (a growing state: rows along the position axis)
                r = g.seq // want.shape[0]
                assert r * want.shape[0] == g.seq, f"{name} L{i}: {tuple(want.shape)} rows for {g.seq} positions"
                lo, hi = pl // r, seq // r
                want, o, ow = want[lo:hi], o[lo:hi], ow[lo:hi]
                rows = f"rows [{lo}, {hi})"
            else:
                rows = "in full"
            if want.is_floating_point():
                en = _float_entry(ow, want)
                e, eo = rel(o, want), en["rel"]
            else:
                en = {"overlap": index_overlap(ow, want), "overlap_res": _overlap_res(want)}
                e, eo = 1.0 - index_overlap(o, want), 1.0 - en["overlap"]
            key = f"lg_chunk_err_{name}_L{i:02d}"
            lim = E.err_limit({key: en}, key)
            metrics.record(key, e)
            metrics.record(f"{key}_limit", lim)
            metrics.record(f"lg_chunk_official_{name}_L{i:02d}", eo)
            print(f"  last chunk, {name} L{i} {rows}: device {e:.6f}, official {eo:.6f}, limit {lim:.6f}", flush=True)
            if e > lim:
                failed.append(
                    f"{key} {e:.5g} > limit {lim:.5g} (the last chunk's {rows}; calib {E.CALIB} x the official "
                    f"reference's {eo:.5g} on the same rows, one rounding / one miss at least)"
                )
