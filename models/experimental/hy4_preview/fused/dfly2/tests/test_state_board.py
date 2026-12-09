# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The drafter's state on the decode model (fused/dfly2/state.py; the WP3 row of hy4_specs/dfly2_device_spec.md):
the five selection snapshots behind the paired layers' cuts, RS-stat in the HEAD's site, the keep (K: the fusion's
hidden half of every row behind the HEAD, gathered, scaled by the row's own scalar, into a DRAM page).

    mock (the model is built and every program of a pass with the state compiles; L1 reported; nothing runs):
        HY4_MOCK=1 HY4_DM_PACK=1 HY4_IN_SHARDED=1 pytest <this file>::test_state
    board (NOT run without HY4_DFLY2_BOARD=1; preview weights, the drafter's hidden half random unless
    HY4_DFLY2_WEIGHTS holds converted files, with HY4_DFLY_SHARD naming shard 245):
        HY4_DFLY2_BOARD=1 HY4_DF3_LAYERS=78 pytest <this file>
The meshes (spec 3.4 R6): test_state, test_e1, test_snapshot_copy, test_state_programs build the bench form
(DecodeModel) on the draft ring (state.worker_l1()); test_survives builds the serving form (PrefillDecodeModel, the
state attached inside its build) on the DEFAULT ring, as PrefillDecodeModel.open opens it (HY4_RING_EXTRA, unset: 0).

Board proofs (spec WP3):
  test_state          snapshots equal read_selection taken right behind each paired layer's cut (every row, every
                      chip's stripes); the 8 scalars equal rsqrt(mean(h^2) + 1e-5) of read_hidden to 1e-5 relative;
                      the kept rows against the host control r(h) (h H''^T) on the stored H'' (NOT a constant
                      scalar): PCC >= 0.9999 and every value within the BFP8 stream's bound
  test_e1             logits of three passes bit-equal with and without the capture (snapshot copies, RS-stat in the
                      HEAD's site, the keep behind it): the define changes no backbone site
  test_survives       the snapshots and the kept rows bit-equal before and after a prefill pass and KV copies
                      between two decode passes, and the next decode pass at rest (the workbench + pool form; on the
                      mock: built, a pass with the state compiled, the L1 budget reported)

    HY4_DF3_LAYERS (6; 78 for the paired layers 61, 65, 69, 73, 77; fewer: the model's first full-indexer layers
    stand in for them)  HY4_DF3_SPLIT (tp8g4)
Lines start with HY4_DF3.
"""

import os
from pathlib import Path

import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import state as S
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.model.program import is_mock, worker_l1_size
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DF3_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF3_SPLIT", "tp8g4")
EPS = 1e-5
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
TRACE_REGION = 64 << 20
SERVING_SEQ = 16384  # the workbench + pool form's longest conversation in test_survives (two frames)
# the draft form's ring (state.worker_l1): on the RING_EXTRA ring the keep's 1,600 B a core do not fit beside the
# model (its first layer program's buffers clash with the keep's go words by 64 B)
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=S.worker_l1()), MESH)],
    indirect=True,
    ids=["8x4"],
)


def _serving_region() -> int:
    """PrefillDecodeModel.open's trace region for one prefill stack."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import trace_region_bytes

    return trace_region_bytes(1)


TRACE_REGION_SERVING = _serving_region()
board_or_mock = pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")
board_only = pytest.mark.skipif(is_mock() or not BOARD, reason="the board only, with HY4_DFLY2_BOARD=1")


def fusion_half(mesh_device, hidden=6144):
    """(mesh stream, H'' [out, in] fp32): the converted drafter's when $HY4_DFLY2_WEIGHTS has them, else a random
    H'' of the real one's size (the device arithmetic does not depend on which)."""
    out = os.environ.get("HY4_DFLY2_WEIGHTS")
    if out and (Path(out) / WT.STAMP_FILE).is_file():
        # (the mechanical configuration: the preview's backbone in $HY4_HF_MODEL, shard 245 by $HY4_DFLY_SHARD; the
        # Hy4 one when $HY4_HF_MODEL is tencent/Hy4. Tests refuse neither: spec 4.5)
        source = WT.Source.from_shard()
        want = WT.run_stamp(source, mechanical=True)
        stream = WT.load_halves(mesh_device, out, want)["fusion_hidden"]
        return stream, WT.Parts(source).halves()["fusion_hidden"]
    from models.experimental.hy4_preview.fused.projections import program as P

    g = torch.Generator().manual_seed(245)
    w = torch.randn(hidden, hidden, generator=g) * hidden**-0.5
    shards = [P.host_shard(WT.half_stream(w, c), WT.HALF_FMT) for c in range(WT.CHIPS)]
    return P.mesh_stream(mesh_device, shards), w


def build(mesh_device, state=True, **kw):
    from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=8192,
        trace=False,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        latent_eps=EPS,
        keep_logits=True,
        **kw,
    )
    paired = tuple(l for l in S.PAIRED if l < LAYERS) if LAYERS > max(S.PAIRED) else tuple(model.full[:5])
    ds, w = None, None
    if state:
        stream, w = fusion_half(mesh_device)
        l1 = model.st.l1_bytes()
        ds = S.DraftState(model, stream, layers=paired)
        assert ds.attach() == list(paired), (paired, model.full)
        logger.info(
            f"HY4_DF3 L1 tensors a core: the model {l1} B, with the drafter's state {model.st.l1_bytes()} B (the "
            f"keep's parameter page on the hub and its units' go words; the snapshots and the kept rows are DRAM)"
        )
    return model, ds, w, paired


def bind(model):
    model.set_tables([model.identity_frames(r) for r in range(8)])
    for r in range(8):
        model.bind_row(r, 0)


def run_pass(model, ds, paired, tokens, positions):
    """One pass program by program: the keep behind the HEAD; read_selection right behind each paired cut."""
    seen = {}

    def after(name):
        if ds is not None and name == "head":
            ds.keep.launch()
        for i, layer in enumerate(paired):
            if name in (f"cut[{layer}]", f"sel[{layer}]") and not is_mock():
                seen[i] = model.read_selection()

    ids = model.step_probed(tokens, positions, after)
    return ids, seen


@galaxy
@board_or_mock
@pytest.mark.timeout(0)
def test_state(mesh_device):
    model, ds, w, paired = build(mesh_device)
    label = f"[{LAYERS} layers, paired {paired}]"
    assert model.head.rs_stat
    bind(model)
    g = torch.Generator().manual_seed(3)
    tokens = [int(v) for v in torch.randint(100, 100_000, (8,), generator=g)]
    from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB

    with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
        for p in range(3):
            tokens, seen = run_pass(model, ds, paired, tokens, [p] * 8)
    if is_mock():
        budget = LB.report(mesh_device, buffers, S.worker_l1())
        logger.info(
            f"HY4_DF3 state {label}: built and compiled on the mock: snapshot copies behind {paired}, RS-stat in the "
            f"HEAD's site, the keep's three programs; L1 tensors {model.st.l1_bytes()} B per core; DRAM a chip "
            f"{ds.nbytes()}; the bench form's L1 budget on the draft ring {budget}"
        )
        assert budget["margin"] >= 0, budget
        return
    ttnn.synchronize_device(mesh_device)
    status = {**model.status(), **{("keep", c): v for c, v in ds.keep.read_status().items()}}
    assert not status, f"{label}: not at rest: {str(status)[:600]}"
    failed = []
    for i, layer in enumerate(paired):
        snap = ds.snapshots.selection(i)
        same = [bool(torch.equal(snap[r], seen[i][r])) for r in range(8)]
        logger.info(f"HY4_DF3 {label} snapshot of layer {layer}: rows equal to read_selection {same}")
        if not all(same):
            failed.append(f"snapshot {layer}: {same}")
    h = model.read_hidden()
    want = torch.rsqrt(h.double().pow(2).mean(-1) + EPS)
    s = ds.keep.read_scalars()
    worst = ((s.double() - want).abs() / want).max().item()
    from models.experimental.hy4_preview.tests.common import pcc

    stored = [WT.half_operand(C.stored_right(w, "bfp8"), c) for c in range(WT.CHIPS)]
    control = S.host_kept(h, stored, EPS)
    kept = ds.keep.read_kept()
    # the bound: the BF16 of the 32 partials and of their sum, of F and of the kept row (2^-8 each), on the sum of
    # magnitudes of the partials
    mag = sum((h[:, c * 192 : (c + 1) * 192].abs() @ stored[c].abs()) for c in range(WT.CHIPS))
    bound = want.float()[:, None] * mag * 2.0**-6 + control.abs() * 2.0**-7
    beyond = int(((kept - control).abs() > bound).sum())
    p = pcc(control, kept)
    logger.info(
        f"HY4_DF3 {label}: RS-stat s {[round(float(v), 5) for v in s]}, worst relative error against "
        f"rsqrt(mean(h^2) + eps) of read_hidden {worst:.2e}; kept rows against the host control (the row's own "
        f"scalar, stored H''): pcc {p:.7f}, {beyond} of {kept.numel()} values beyond the bound"
    )
    if worst > 1e-5:
        failed.append(f"scalars {worst:.2e}")
    if p < 0.9999 or beyond:
        failed.append(f"kept rows pcc {p} beyond {beyond}")
    assert not failed, "; ".join(failed)


@galaxy
@board_only
@pytest.mark.timeout(0)
def test_e1(mesh_device):
    """E1 for the capture: the same three passes with and without the drafter's state give bit-equal logits."""
    g = torch.Generator().manual_seed(4)
    first = [int(v) for v in torch.randint(100, 100_000, (8,), generator=g)]
    logits = {}
    for with_state in (False, True):
        model, ds, _, paired = build(mesh_device, state=with_state)
        bind(model)
        tokens, out = first, []
        for p in range(3):
            tokens, _ = run_pass(model, ds, paired, tokens, [p] * 8)
            out.append(model.read_logits())
        logits[with_state] = out
        model.close()  # (the mesh is the fixture's: close() releases the model's registrations, not the mesh)
        del model, ds
        import gc

        gc.collect()
    same = [bool(torch.equal(a, b)) for a, b in zip(logits[False], logits[True])]
    logger.info(f"HY4_DF3 E1 [{LAYERS} layers]: logits of the three passes bit-equal with and without the state {same}")
    assert all(same)


# The serving form's mesh (spec 3.4 R6 decision 1): PrefillDecodeModel.open opens the DEFAULT ring (HY4_RING_EXTRA
# unset) with the trace region of one prefill stack; the PrefillDecodeModel form's own L1 tensors (588,608 B a core
# at 6 layers) do not fit the draft ring, state or no state (the lead's run of 2026-12-08 on the draft ring: 4,096 B
# over, dfly_b5_state_L6.log).
SERVING_RING = int(os.environ.get("HY4_RING_EXTRA", "0"))
serving = pytest.mark.parametrize(
    "device_params, mesh_device",
    [
        (
            dict(
                pb.device_params(), trace_region_size=TRACE_REGION_SERVING, worker_l1_size=worker_l1_size(SERVING_RING)
            ),
            MESH,
        )
    ],
    indirect=True,
    ids=["8x4-serving"],
)


def build_serving(mesh_device, drafter=None, layers=None, split=None):
    """PrefillDecodeModel(dfly=True) in the workbench + pool form with the drafter's state attached INSIDE its build
    (PrefillDecodeModel.on_decode_built: the state's DRAM in the decode side's range, its L1 writes in the restore's
    image, the snapshot copies in the captured step). The latent eps is the checkpoint's (None), which must be the
    prefill stack's (1e-6, the mechanical configuration's backbone; spec 4.3 refuses another). On the mock: the workbench's two tensors handed
    in, no stack. drafter: a fused/dfly2 section.py Drafter for the decode model (the paired layers are then its); layers,
    split: the depth and expert split (default this file's HY4_DF3_LAYERS, HY4_DF3_SPLIT).
    Returns (pdm, ds, paired, L1 a core before / after the state). The calling test SKIPS when the prefill stack's
    latent eps is not the checkpoint's (tencent/Hy4 until the stack carries 1e-5: prefill_decode_model.py
    stack_eps_differs)."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel, stack_eps_differs

    if stack_eps_differs():
        pytest.skip(stack_eps_differs())
    LAYERS_ = LAYERS if layers is None else int(layers)
    made = {}

    def attach(pdm):
        model = pdm.dm
        if model.drafter is not None:
            paired = tuple(model.drafter.paired)
        else:
            paired = tuple(l for l in S.PAIRED if l < LAYERS_) if LAYERS_ > max(S.PAIRED) else tuple(model.full[:5])
        stream, _ = fusion_half(mesh_device)
        before = model.st.l1_bytes()
        ds = S.DraftState(model, stream, layers=paired)
        assert ds.attach() == list(paired), (paired, model.full)
        made.update(ds=ds, paired=paired, l1=(before, model.st.l1_bytes()))

    kw = dict(layers=LAYERS_, max_positions=SERVING_SEQ, dfly=True, keep_logits=True, mlp_split=split or SPLIT)
    if drafter is not None:
        kw["drafter"] = drafter
    if is_mock():
        from models.experimental.hy4_preview.fused.kv_store import device as kv_device
        from models.experimental.hy4_preview.fused.kv_store import frames as fr
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        full = sum(PP.is_full(n) for n in range(LAYERS_))
        lat = fr.Kind("latent", LAYERS_, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
        idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
        kw["stores"] = tuple(
            kv_device.allocate(mesh_device, fr.Store(kind, 1, SERVING_SEQ // fr.FRAME_TOKENS).geometry, 1)
            for kind in (lat, idx)
        )
        kw["pool_frames"] = 16
    else:
        kw["pool_frames"] = "auto"
        # at 78 layers the pool needs layers on one copy of the experts (HY4_PDM_SHARED, as test_board_engine.py)
        shared = [int(v) for v in os.environ.get("HY4_PDM_SHARED", "").split(",") if v]
        if shared:
            kw["shared_layers"] = shared
    PrefillDecodeModel.on_decode_built = staticmethod(attach)  # (a plain function on the class would bind)
    try:
        pdm = PrefillDecodeModel(mesh_device, **kw)
    finally:
        PrefillDecodeModel.on_decode_built = None
    return pdm, made["ds"], made["paired"], made["l1"]


@serving
@board_or_mock
@pytest.mark.timeout(0)
def test_survives(mesh_device):
    """R1: the state of a decode pass is intact after a prefill pass in the workbench and KV copies (out of the
    workbench, inside the pool) before the next decode pass; on the serving form's mesh (the default ring). On the
    mock: built and every program of a pass with the state compiled; the L1 budget reported (spec R6)."""
    from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB

    pdm, ds, paired, (l1_model, l1_state) = build_serving(mesh_device)
    model = pdm.dm
    label = f"[{LAYERS} layers, paired {paired}, the serving form on ring extra {SERVING_RING}]"
    try:
        assert model.dfly and model.head.rs_stat and model.latent_eps == pdm.stack_latent_eps
        # every row bound to a conversation of its own: pool frame 1 + r (frame 0 and the copies' frames stay free)
        pdm.set_tables([[1 + r] for r in range(8)])
        for r in range(8):
            model.bind_row(r, 0)
        g = torch.Generator().manual_seed(5)
        tokens = [int(v) for v in torch.randint(100, 100_000, (8,), generator=g)]
        with LB.ProgramBuffers(tuple(mesh_device.shape)) as seen:
            for p in range(2):
                tokens, _ = run_pass(model, ds, paired, tokens, [p] * 8)
        budget = LB.report(mesh_device, seen, worker_l1_size(SERVING_RING))
        logger.info(
            f"HY4_DF3 L1 {label}: the decode model {l1_model} B a core, with the drafter's state {l1_state} B; "
            f"budget {budget}"
        )
        if is_mock():
            assert budget["margin"] >= 0, budget
            logger.info(f"HY4_DF3 R1 {label}: built and every program of a pass with the state compiled on the mock")
            return

        def image():
            ttnn.synchronize_device(mesh_device)
            snaps = [
                ttnn.to_torch(t) for i in range(len(paired)) for t in ttnn.get_device_tensors(ds.snapshots.tables[i])
            ]
            return snaps, ds.keep.read_kept()

        status = {**model.status(), **{("keep", c): v for c, v in ds.keep.read_status().items()}}
        assert not status, f"{label}: not at rest: {str(status)[:600]}"
        before = image()
        assert any(bool(t.any()) for t in before[0]) and bool(before[1].any()), "the state is empty: nothing to keep"
        # a prefill pass in the workbench (its frame 0), then the copies: the workbench's frame 0 into pool frame 9 and
        # pool frame 9 into pool frame 10 (none of them a decode row's)
        prompt = [int(v) for v in torch.randint(100, 100_000, (300,), generator=g)]
        pdm.prefill_bench(prompt, 0, 256)
        pdm.copy_out([(0, 9)])
        pdm.copy_pool([(9, 10)])
        after = image()
        same_snaps = [bool(torch.equal(a, b)) for a, b in zip(before[0], after[0])]
        same_kept = bool(torch.equal(before[1], after[1]))
        # the next decode pass on the same rows: the prefill pass wrote over the L1 the frame tables are in
        # (PrefillDecodeModel marks them stale; DecodeModel.rewrite_tables puts them back, as pdm.decode does)
        if pdm._tables_stale:
            pdm.table_s += model.rewrite_tables()
            pdm._tables_stale = False
        tokens, _ = run_pass(model, ds, paired, tokens, [2] * 8)
        status = {**model.status(), **{("keep", c): v for c, v in ds.keep.read_status().items()}}
        logger.info(
            f"HY4_DF3 R1 {label}: across a prefill pass and two KV copies the snapshots are bit-equal "
            f"{all(same_snaps)} ({same_snaps.count(False)} of {len(same_snaps)} chip tables differ), the kept rows "
            f"{same_kept}; the next decode pass ran (ids {tokens}), status {str(status)[:200] or 'at rest'}"
        )
        assert all(same_snaps) and same_kept and not status
    finally:
        pdm.close()


@galaxy
@board_or_mock
def test_snapshot_copy(mesh_device):
    """The copy program alone: a table of the cut's shape with random words on every chip -> snapshot 2, every word
    equal; the other snapshots untouched."""
    snaps = S.Snapshots(mesh_device)
    g = torch.Generator().manual_seed(6)
    chips = mesh_device.get_num_devices()
    words = [
        torch.randint(0, 1 << 31, (1, 1, 1 + S.ROWS, S.TOPK), generator=g, dtype=torch.int64) for _ in range(chips)
    ]
    host = ttnn.from_host_shards(
        [ttnn.from_torch(w.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT) for w in words],
        mesh_device.shape,
    )
    table = ttnn.to_device(host, mesh_device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    snaps.copy(2, table)
    if is_mock():
        logger.info(f"HY4_DF3 snapshot copy: compiled on the mock; {snaps.nbytes()} B of DRAM a chip")
        return
    ttnn.synchronize_device(mesh_device)
    bad = []
    for d in range(chips):
        got = ttnn.to_torch(ttnn.get_device_tensors(snaps.tables[2])[d]).to(torch.int64) & 0xFFFFFFFF
        if not torch.equal(got.reshape(-1), words[d].reshape(-1)):
            bad.append(d)
        other = ttnn.to_torch(ttnn.get_device_tensors(snaps.tables[1])[d])
        if bool(other.any()):
            bad.append(("touched", d))
    logger.info(f"HY4_DF3 snapshot copy: {chips} chips, chips with a wrong word {bad}")
    assert not bad


@galaxy
@pytest.mark.skipif(not is_mock(), reason="the mock only: compiles the state's programs one by one")
@pytest.mark.timeout(0)
def test_state_programs(mesh_device):
    """The programs of the state alone on the mock, on the decode model they belong to: the HEAD with RS-stat in its
    root site, the keep's three programs, the snapshot copies behind the paired cuts. (A whole pass with the state:
    test_state.)"""
    from models.experimental.hy4_preview.fused.model.program import Stack

    model, ds, _, paired = build(mesh_device)
    model.head.launch(model.ids_out, model.kept)
    ds.keep.launch()
    by_key = {s.key: s for s in model.st.layers}
    Stack.launch([(f"snap[{l}]", *by_key[l].snap) for l in paired])
    site = model.st.site
    root = (site.cores[0].x, site.cores[0].y)
    from models.experimental.hy4_preview.fused.ihc_site.tests.test_rs import cb_bytes

    s_io, s_desc = site.rs_scale_program(model.st.a.f, ds.keep.kept)
    logger.info(
        f"HY4_DF3 the state's programs [{LAYERS} layers, paired {paired}]: HEAD with RS-stat, keep (hidden half, "
        f"gather, RS-scale), {len(paired)} snapshot copies compiled on the mock; RS-scale's buffers on the root site "
        f"core {root}: {cb_bytes(s_desc, root)} B; L1 tensors {model.st.l1_bytes()} B per core"
    )
