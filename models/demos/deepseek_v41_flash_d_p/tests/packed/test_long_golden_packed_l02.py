# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""GL.4 (OWNER 2026-12-16): the packed 4x2k long-history golden check, layers 0-2 at 512k, the SHIPPED thresholds.

Four requests, each with its own 512k history: the spec ladder's rungs ``s524288_c2048_l02_r0..r3`` (results/
GL.4_golden.sh; agentic_cc from offset 0 / 8192 / 16384 / 24576, 2048-token chunks, layers 0, 1, 2). The slices
overlap in text but differ at every position, so a request given another's history fails its comparison. Each golden
holds the last chunk's layer outputs (and layer 0's input), every state at the end (window rings, layer 2's
compressed KV, index keys, top-k ids over every position) and the fixed-size states' snapshot before the last chunk
(``state_snapshots``: 522240), all that this test reads.

The ONE-CHUNK form (bringup SKILL.md 'Standing test-cost rules'; test_long_golden_l02's LG_BUILD=last is the model):
    1. request k's golden state before its last chunk (state.load_prefix: the fixed-size states from the snapshot at
       522240, the growing ones sliced to it; the slot's id history for the engram tails) into its own slot k
    2. ONE packed chunk of 8192 rows: four 2048-token segments, segment k = request k's last chunk [522240, 524288) in
       slot k, through the packed serving path (PACKED=on, the gate's packed env, the shipped settings: nothing forced)
    3. per request: the chunk's layer outputs split by request (its segment's rows, packed_common.boundary_rows) and
       every state of its slot read back, compared with ITS OWN golden (test_long_golden_l02's comparison code:
       check_states over every position, _chunk_check over the chunk's own rows), each limit calib x that golden's
       drift (drift-<rung>.json, the official golden of the same rung: F128 / F134 / F135), never a fixed bar,
       every state but ``topk_idx`` (OV-179): the top-k ids are not served (serving_contract.md: recomputed every
       chunk); only the single path stores them in the request state (tt/model.py ``st.put(st.topk, ...)``), so a
       packed chunk leaves the slot's topk_idx unwritten (-1) and its missed fraction is 1.0 by construction. The
       packed chunk's top-k is checked where it is computed instead: every block top-k call against the plain top-k
       of the same scores on the device (lgp_bsel_mismatches == 0, tie rows counted)
On the gate's shared load (OV-151 / F283: the spec's layers, the determinism unit's request, BATCH_SHARED); only
layers 0-2 run (the layers whose prefix the goldens set).

The long-history paths must have been switched on by the SHIPPED thresholds on that chunk (asserted, recorded):
    the gather engine     PACKED_GATHER_ENGINE=on and the chunk's longest history 522240 >= GATHER_ENGINE_MIN_HIST
                          (393216): gather_hide.STATS engine_chunks +1
    the block top-k       every indexer call due at the packed threshold (INDEXER_BLOCK_SELECT_MIN_PACKED auto: 196608
                          keys; layer 2's 261120 keys) took it, at least one did; each call verified against the plain
                          top-k of the same scores on the device (BSEL_CHECK, test_long_golden_l02._Bsel: tie rows
                          counted, mismatches must be 0)
Metrics, per request k (suffix ``_r<k>`` before any ``_limit``): err_layer_L0i_r<k>, err_state_<name>_L0i_r<k>,
lg_chunk_err_<name>_L0i_r<k> (each with its _limit); and lgp_paths_on (1 = both paths on by the thresholds),
lgp_engine_chunks, lgp_block_topk_calls, lgp_plain_topk_calls, lgp_bsel_{calls,rows,tie_rows,mismatches},
lgp_prefix_load_seconds, lgp_chunk_seconds, lgp_state_read_seconds, lgp_unit_seconds, model_load_s.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \\
        "BRINGUP_CHUNK=8192 DS41_PACKED=on <the gate's packed env> scripts/run_safe_pytest.sh --run-all --no-precompile \\
         models/demos/deepseek_v41_flash_d_p/tests/packed/test_long_golden_packed_l02.py"
(``LGP_RUNGS`` names other rungs of the same form, e.g. the smoke s4096_c2048_l02_r0..r3.)
"""

from __future__ import annotations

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
from models.demos.common.bringup.testing.ladder import rel

S = spec()
pytestmark = device_timeout(S)
BATCH_SHARED = True
BATCH_ITEM_VARS = ("LGP_RUNGS",)
BATCH_MAX_SEQ = 524288  # every slot's history (core/batch.SEQ_MARK: one line)
RUNGS = tuple(
    r for r in os.environ.get("LGP_RUNGS", ",".join(f"s524288_c2048_l02_r{k}" for k in range(4))).split(",") if r
)
LAYERS = [0, 1, 2]
CHUNK, SEG = 8192, 2048  # the load's chunk (one packed chunk) and each request's segment


def _mod(name: str):
    return importlib.import_module(f"models.demos.deepseek_v41_flash_d_p.tt.{name}")


def _tagged(record, tag: str):
    """metrics.record with ``tag`` in every name, before a trailing ``_limit`` / ``_waived`` (the gate pairs
    ``<metric>`` with ``<metric>_limit``): one request's metrics beside the others'."""

    def rec(name: str, value, *a, **kw):
        for end in ("_limit", "_waived"):
            if name.endswith(end):
                return record(name[: -len(end)] + tag + end, value, *a, **kw)
        return record(name + tag, value, *a, **kw)

    return rec


NOT_SERVED = ("topk_idx",)  # OV-179: request state a packed chunk never fills (the module docstring)


class _Served:
    """A golden whose layer states are the served ones (``NOT_SERVED`` left out), for the comparisons only."""

    def __init__(self, g: Golden):
        self._g = g

    def __getattr__(self, name: str):
        return getattr(self._g, name)

    def state(self, i: int, at: int | None = None) -> dict:
        return {n: t for n, t in self._g.state(i, at=at).items() if n not in NOT_SERVED}


@mesh_parametrize(timeout_s=3600)
def test_long_golden_packed_l02(mesh_device, monkeypatch, request):
    if mesh_device is None:
        pytest.skip("device test")
    from models.demos.deepseek_v41_flash_d_p.tests.packed import packed_common as PCM
    from models.demos.deepseek_v41_flash_d_p.tests.packed import test_long_golden_l02 as LG

    PCM, LG = importlib.reload(PCM), importlib.reload(LG)  # (the resident runner keeps helper modules: this file's)
    PD, IX, GH, GE = _mod("packed_device"), _mod("indexer"), _mod("gather_hide"), _mod("gather_engine")
    ChunkDescriptor, Segment = _mod("packed").ChunkDescriptor, _mod("packed").Segment
    from models.demos.deepseek_v41_flash_d_p.tt.settings import settings

    # ---- the four goldens: one form, one seq, each its own slice of the text
    assert len(RUNGS) == 4, f"a 4x2k chunk: 4 requests, got {RUNGS}"
    gs = [Golden.for_rung(S, r) for r in RUNGS]
    for r, g in zip(RUNGS, gs):
        assert g.layers == LAYERS, f"golden {g.dir} holds layers {g.layers}, not {LAYERS}"
        assert g.manifest.get("text_name"), f"golden {g.dir}: not a long-text rung (no text_name)"
        assert g.chunk == SEG, f"golden {g.dir}: chunk {g.chunk}, a request's segment is {SEG}"
    seq = gs[0].seq
    assert all(g.seq == seq for g in gs), [g.seq for g in gs]
    offs = [g.manifest.get("text_offset") for g in gs]
    assert len(set(offs)) == len(gs), f"the requests must be distinct slices of the text: text_offset {offs}"
    last = seq // SEG - 1
    p0 = last * SEG  # 522240: every request's history before the chunk
    toks = [g.tokens() for g in gs]
    assert all(t.numel() == seq for t in toks)
    for a in range(len(toks)):
        for b in range(a + 1, len(toks)):
            assert not torch.equal(toks[a][p0:], toks[b][p0:]), f"requests {a} and {b} share their last chunk"

    assert int(S.data["target"]["chunk"]) == CHUNK, f"run with BRINGUP_CHUNK={CHUNK} (one packed 4 x {SEG} chunk)"
    from models.demos.deepseek_v41_flash_d_p.tt.runners.adapter import table_seq

    if table_seq(int(S.data["target"]["seq"]), CHUNK) < seq:  # (DS41-279: the load's tables reach the history)
        monkeypatch.setitem(S.data["target"], "seq", seq)
    # OV-151 / F283: the gate's one load, the determinism unit's request (every spec layer), never one of its own
    model = S.hooks().device_model(mesh_device, S, list(S.layers()), lm_head=False)
    held = list(getattr(model, "layers", S.layers()))
    assert set(LAYERS) <= set(held), f"the shared model holds layers {held}, not {LAYERS}"
    metrics.record("model_load_s", round(getattr(model, "load_seconds", 0.0), 1))
    assert model.chunk == CHUNK, f"the held model's chunk is {model.chunk}, not {CHUNK}"
    assert seq <= model.max_seq, f"the load's tables reach {model.max_seq} < {seq}"
    t_unit = time.time()

    # ---- the indexer calls' block top-k decisions (DS41-380: the held indexers' module globals and sys.modules')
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
                due = elig and int(kv_len) >= glb["bsel_min"](packed)  # (the shipped threshold's choice)
                decisions.append(dict(got=bool(got), elig=elig, due=bool(due), kv=int(kv_len), packed=bool(packed)))
            return got

        return use_block_select

    bsel = LG._Bsel()
    for d in gl:
        monkeypatch.setitem(d, "use_block_select", _wrap(d["use_block_select"], d))
    # BSEL_CHECK is a one-slot list (tt/indexer.py, DS41-590): set in place, restored after
    for chk in {id(d["BSEL_CHECK"]): d["BSEL_CHECK"] for d in gl}.values():
        request.addfinalizer(lambda chk=chk, old=chk[0]: chk.__setitem__(0, old))
        chk[0] = bsel

    # ---- every request's golden state before its last chunk into its own slot (one capacity, DS41-381)
    t0 = time.time()
    states = []
    for g, t in zip(gs, toks):
        st = model.new_state(seq)
        for i in LAYERS:
            st.load_prefix(i, g.state(i, at=p0), p0)
        st.load_tokens(t[:p0])  # (the slot's id history: its engram tails)
        states.append(st)
    model.sync()
    t_prefix = time.time() - t0
    metrics.record("lgp_prefix_load_seconds", round(t_prefix, 2))

    # ---- ONE packed chunk: segment k = request k's last chunk in slot k, the shipped settings
    desc = ChunkDescriptor.packed(CHUNK, [Segment(k, p0, p0 + SEG) for k in range(len(gs))])
    ids = desc.pack_ids([t[p0:seq].long() for t in toks])
    trail = {k: {} for k in range(len(gs))}

    def on_layer(i, h):
        if i in LAYERS:
            for k in range(len(gs)):
                trail[k][i] = PCM.boundary_rows(model, h, desc, k, SEG)

    eng0 = int(GH.STATS.get("engine_chunks", 0))
    decisions.clear()
    bsel.calls, bsel.verify = 0, True
    t0 = time.time()
    try:
        with PCM.packed("on"):
            PD.run_chunk(model, desc, ids, states, LAYERS, last=False, on_layer=on_layer)
        model.sync()
    finally:
        bsel.verify = False
    t_chunk = time.time() - t0
    engine = int(GH.STATS.get("engine_chunks", 0)) - eng0
    metrics.record("lgp_chunk_seconds", round(t_chunk, 2))

    # ---- the long-history paths, as the shipped thresholds choose them at this chunk
    want_engine = settings.get("PACKED_GATHER_ENGINE") == "on" and GE.pick(
        [p0] * len(gs), int(settings.get("GATHER_ENGINE_MIN_HIST"))
    )
    taken = sum(x["got"] for x in decisions)
    due = sum(x["due"] for x in decisions)
    why = []
    if not want_engine:
        why.append(
            f"the shipped settings do not choose the gather engine at {p0} (PACKED_GATHER_ENGINE "
            f"{settings.get('PACKED_GATHER_ENGINE')}, GATHER_ENGINE_MIN_HIST {settings.get('GATHER_ENGINE_MIN_HIST')})"
        )
    if engine != 1:
        why.append(f"the gather engine took {engine} chunks (want 1: longest history {p0})")
    if not due:
        why.append(f"no indexer call due for the block top-k at the packed threshold: {decisions[:3]}")
    if any(x["due"] and not x["got"] for x in decisions):
        why.append(f"the block top-k was due on {due} calls, taken on {taken}: {decisions[:3]}")
    # OV-154 / OV-170: the PACKED threshold chose the block top-k on some call, and every due call was a packed one
    if not any(x["packed"] and x["got"] for x in decisions):
        why.append(f"no packed indexer call took the block top-k at the packed threshold: {decisions[:3]}")
    if any(x["due"] and not x["packed"] for x in decisions):
        why.append(f"a due indexer call was not packed: {[x for x in decisions if x['due'] and not x['packed']][:3]}")
    if bsel.calls != taken:
        why.append(f"{bsel.calls} block top-k calls, {taken} decisions took it")
    if taken and bsel.acc["calls"] != taken:
        why.append(f"{bsel.acc['calls']} of {taken} block top-k calls verified")
    paths_on = int(not why)
    metrics.record("lgp_engine_chunks", engine)
    metrics.record("lgp_block_topk_calls", bsel.calls)
    metrics.record("lgp_plain_topk_calls", len(decisions) - taken)
    metrics.record("lgp_paths_on", paths_on, why="; ".join(why)[:500])
    for k, v in bsel.acc.items():
        metrics.record(f"lgp_bsel_{k}", v)
    print(
        f"4x{SEG} at {p0} ({', '.join(RUNGS)}): gather engine {engine}; block top-k {bsel.calls} calls ({taken} of "
        f"{len(decisions)} decisions, due {due}); verified vs the plain top-k {bsel.acc}; prefix load "
        f"{t_prefix:.1f} s, chunk {t_chunk:.1f} s",
        flush=True,
    )

    # ---- each request vs ITS OWN golden (test_long_golden_l02's comparison), its metrics tagged _r<k>
    failed = []
    if bsel.acc["mismatches"]:
        failed.append(f"the block top-k is not the plain top-k up to ties: {bsel.acc}")
    record = metrics.record
    t0 = time.time()
    for k, (r, g) in enumerate(zip(RUNGS, gs)):
        drift = E.load(g.dir, r)
        mine = []
        monkeypatch.setattr(metrics, "record", _tagged(record, f"_r{k}"))
        try:
            for i in LAYERS:
                want = g.layer(last, i)["out"].float()
                got_i = trail[k][i]
                assert got_i.shape == want.shape, f"request {k} layer {i}: {tuple(got_i.shape)} vs {tuple(want.shape)}"
                e = rel(got_i, want)
                metrics.record(f"pcc_layer_L{i:02d}", metrics.pcc(got_i, want))
                metrics.record(f"err_layer_L{i:02d}", e)
                E.check(drift, f"layer_L{i:02d}", f"err_layer_L{i:02d}", e, mine)
                print(f"request {k} ({r}) layer {i}: rel {e:.6f} (limit {E.err_limit(drift, f'layer_L{i:02d}'):.6f})")
            got = {i: states[k].to_torch(i, seq) for i in LAYERS}
            gs_k = _Served(g)  # OV-179: no topk_idx comparison (not served; checked by lgp_bsel_mismatches)
            LG.check_states(LG._Read(got), gs_k, LAYERS, seq, drift, mine, S.get("tests.waivers"))
            LG._chunk_check(got, gs_k, seq, p0, mine)  # (the chunk's own rows: over every position the prefix dilutes)
            del got
        finally:
            monkeypatch.setattr(metrics, "record", record)
        failed += [f"request {k} ({r}): {m}" for m in mine]
    metrics.record("lgp_state_read_seconds", round(time.time() - t0, 2))
    for st in states:
        st.free()
    metrics.record("lgp_unit_seconds", round(time.time() - t_unit, 1))
    assert paths_on, "; ".join(why)
    assert not failed, "\n".join(failed)
