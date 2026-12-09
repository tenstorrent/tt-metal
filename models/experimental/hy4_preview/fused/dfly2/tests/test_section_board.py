# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The draft section on the decode model (fused/dfly2/section.py; the WP5 row of hy4_specs/dfly2_device_spec.md):
the draft layers as LayerStates of the Stack (cache_layer L[i], sel snapshot i, P2 in the source form, the draft
group's latent eps through the per-layer hook R5), their scratch rows in the paired layers' slots, Z (final norm +
broadcast, z to DRAM), x host-fed, the BLOCK page host-written. The mechanical configuration: the preview backbone
(backbone latent eps 1e-6) with Hy4's drafter (draft layers 1e-5); on tencent/Hy4 (the Hy4 configuration) the backbone
runs at its checkpoint's 1e-5 as well (the eps of each group is read from the model, not assumed).

    mock (models built, every program of the passes compiled, L1 reported; nothing runs or is compared):
        HY4_MOCK=1 pytest <this file>                       (6 layers: the first full-indexer layers stand in)
        HY4_MOCK=1 HY4_DF5_LAYERS=78 pytest <this file> -k "test_section and all or test_serving_l1"
    board (the lead's; NOT run without HY4_DFLY2_BOARD=1):
        HY4_DFLY2_BOARD=1 [HY4_DF5_LAYERS=78] pytest <this file>
    Both need HY4_DFLY_SHARD (shard 245) and HY4_DFLY2_WEIGHTS (a conversion with the dense containers; the
    mechanical one for the preview backbone), HY4_HF_MODEL the backbone, HY4_MOE_STREAMS its expert streams.

  test_section[1 | all]    the bench form (DecodeModel on the draft ring) with the drafter's state (snapshots; on the
        mock also the keep) and 1 or every draft layer. Board: blocks of 1, 4, 7 and 2 rows behind a history of
        HY4_DF5_P positions (2,100: above the top-k, so the source row's picks are 2,048 of more, asserted), every
        draft taken as accepted so that the sections' source rows are 0, 0, 3 and 6; each block's z read back (the
        root's DRAM copy) against the host control (control.py:
        the stored formats, the FP8 pack of the scratch rows, the history rows as the store holds them, the draft
        layers' eps, the keys' RoPE part cut to 5 significant bits as the LoFi QK^T reads them: key_bits=5, spec
        section 10): PCC >= 0.999 on every row; against the fp32 reference >= 0.997 at 6 layers or fewer (above,
        reported only: spec section 10 ruling 3); the PCCs against the plain control (key_bits None) and the
        scratch rows against the control's packed rows reported; the drop counter 0 on every chip. The history and
        every device read run once BEFORE the host control's load (136 s): the latent store is read whole through the
        mesh composer (section.store_image; one read a block, behind Z), the only host read of an fp8_e4m3 tensor;
        its history rows must not be zeros. Mock: L1 a core,
        the lowest L1 tensor and the largest program buffer set of a pass with the section, on the draft ring.
  test_e1                   the verify pass behind the draft section gives logits bit-equal to the same pass of a model
        WITHOUT a drafter, at contexts below and above 2,048 and across a frame boundary (8,192), every pass compared
  test_timing               t_layer / t_row / t_z / t_snap: the section's trace replayed with 8 and with 1 live row
        (all 8 rows bound to the conversation), Z alone, one snapshot copy alone (t_keep: not measured here)
  test_r5_descriptors       (mock) R5: every backbone P1 / P2 / MLP / selection program of a pass built after the
        draft layers' programs equals, text and arguments, the one built before them (program_digest.describe on
        three chips); against a model without a drafter (dropped before the second build) the text unmasked, and
        the arguments up to constant DRAM shifts; the draft layers' P1 carry 1e-5 (the append's eps
        word, HY4P_NORM_EPS on the query group), the backbone's its checkpoint's (the preview 1e-6 and no define;
        tencent/Hy4 1e-5 and the define); the draft P2 SM_SOURCE on the snapshot, the backbone's not
  test_keep_shares          (mock) R6 decision 2: three more hidden halves on the keep's parameter page and go words
        add 0 B of L1 and compile
  test_serving_l1           (mock) the serving form (PrefillDecodeModel, default ring) with the section and the state:
        a pass, the section and the keep compiled; L1 reported
  test_drops_survive        R1 for the drop counter: the serving form (test_state_board.py's mesh) with the section;
        the counter's DRAM page inside the decode range (mock and board); board: marks written into it survive a
        prefill pass and two KV copies

    HY4_DF5_LAYERS (6) HY4_DF5_SPLIT (tp8g4) HY4_DF5_P (2,100: the history of test_section; test_e1 / test_timing: 40)
Lines start with HY4_DF5.
"""

import gc
import json
import os
import re

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2 import section as SE
from models.experimental.hy4_preview.fused.dfly2 import state as S
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.reference import dfly2 as D
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DF5_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DF5_SPLIT", "tp8g4")
# the history test_section's blocks run behind: above the top-k (2,048), so that a source row's picks are a choice
# (2,048 of more) and not "every position below a"; written 7 positions a pass (history())
HISTORY = int(os.environ.get("HY4_DF5_P", "2100"))
SHORT = 40  # test_e1's history (its phases then jump to 2,044 and 8,188) and test_timing's
BOARD = os.environ.get("HY4_DFLY2_BOARD") == "1"
TRACE_REGION = 64 << 20
MAX_POSITIONS = 16384  # two frames: E1 crosses the first frame's end
IDLE = 0xFFFFFFFF
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=S.worker_l1()), MESH)],
    indirect=True,
    ids=["8x4"],
)
board_or_mock = pytest.mark.skipif(not (is_mock() or BOARD), reason="mock (HY4_MOCK=1) or HY4_DFLY2_BOARD=1")
board_only = pytest.mark.skipif(is_mock() or not BOARD, reason="the board only, with HY4_DFLY2_BOARD=1")
mock_only = pytest.mark.skipif(not is_mock(), reason="the mock only")


def _have_weights():
    out = os.environ.get("HY4_DFLY2_WEIGHTS")
    return bool(out) and os.path.isfile(os.path.join(out, WT.STAMP_FILE)) and bool(os.environ.get("HY4_DFLY_SHARD"))


weights = pytest.mark.skipif(not _have_weights(), reason="HY4_DFLY2_WEIGHTS (a conversion) and HY4_DFLY_SHARD")


def build(mesh_device, drafter=True, keep=False, count=None, max_positions=MAX_POSITIONS):
    """The bench form: DecodeModel(dfly=True, feed=False: the host writes the pass's inputs, so that the section's
    rows run at the pass's own positions) with the draft section and the drafter's state (the snapshots; ``keep``:
    and the keep). ``max_positions``: MAX_POSITIONS (E1 crosses the first frame), test_section one frame (its
    positions stay below HISTORY + sum(BLOCKS): every whole-store read half the bytes). Returns (model, ds)."""
    from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel

    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=max_positions,
        trace=False,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        keep_logits=True,
        feed=False,
        **({"drafter": SE.Drafter(count=count)} if drafter else {}),
    )
    stream = None
    if keep:
        from models.experimental.hy4_preview.fused.dfly2.tests.test_state_board import fusion_half

        stream, _ = fusion_half(mesh_device)
    paired = model.drafter.paired if drafter else (tuple(S.PAIRED) if LAYERS > max(S.PAIRED) else tuple(model.full[:5]))
    ds = S.DraftState(model, stream, layers=paired)
    assert ds.attach() == list(paired), (paired, model.full)
    return model, ds


_HOST_CONTROL = {}  # str(source.path) -> (ref, ctrl, folded): loaded once for test_section's two variants (141 s)


def host_control(source):
    """(the fp32 reference, control_model of it, D.Folded of it) of the drafter's source; kept for the next
    variant (none of the three is written by test_section: z_control runs under no_grad on copies of the stores)."""
    key = str(source.path)
    if key not in _HOST_CONTROL:
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        ref = D.Hy4Dfly2.from_shard(source.path, source.cfg)
        ctrl = C.control_model(ref)
        (embedding,) = PP.checkpoint_tensors(["model.embed_tokens.weight"])
        _HOST_CONTROL[key] = (ref, ctrl, D.Folded(ref, embedding))
    return _HOST_CONTROL[key]


def close(model):
    if model.drafter is not None:
        model.drafter.release()
    model.close()  # (the mesh is the fixture's)
    gc.collect()


def tokens_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [int(v) for v in torch.randint(100, 100_000, (n,), generator=g)]


def history(model, prompt, P):
    """Positions 0 .. P - 1 of the conversation (rows 0 .. 6 bound to it, row 7 to none): up to 7 positions a pass
    on rows 0 .. 6 (as a verify block of the prompt's tokens), the last position ALONE on row 0, so that row 0 of the
    last pass is the source row (position P - 1) of a block at P. Returns the last pass's id of row 0."""
    model.set_tables([model.identity_frames(0)] * (ROWS - 1) + [None])
    ids, p = None, 0
    while p < P:
        W = 1 if p == P - 1 else min(ROWS - 1, P - 1 - p)
        for j in range(W):
            model.bind_row(j, p + j)
        ids = model.step(list(prompt[p : p + W]) + [None] * (ROWS - W), [p + j for j in range(W)] + [0] * (ROWS - W))
        p += W
    return 0 if is_mock() else int(ids[0])


def block_pass(model, bonus, a, drafts, section=None, after=None):
    """ONE pass of the block [bonus, drafts..] on rows 0 .. W - 1 at positions a .. a + W - 1 (the host's tokens);
    ``section`` (x, src): the draft section in front of it (x [8, 6144]; every row of the block reads source row src,
    its block from a). Returns (ids of the block's rows, accepted)."""
    W = 1 + len(drafts)
    tokens = [int(bonus)] + [int(d) for d in drafts] + [None] * (ROWS - W)
    positions = [a + j for j in range(W)] + [0] * (ROWS - W)
    for j in range(W):
        model.bind_row(j, a + j)
    if section is not None:
        x, src = section
        model.drafter.arm(x, [src] * W + [None] * (ROWS - W), [a] * W + [0] * (ROWS - W))
    ids = model.step_probed(tokens, positions, after or (lambda name: None))
    ids = [0 if v is None else int(v) for v in ids[:W]]
    acc = 0
    while acc < len(drafts) and int(drafts[acc]) == ids[acc]:
        acc += 1
    return ids, acc


def pcc(a, b) -> float:
    from models.experimental.hy4_preview.tests.common import pcc as _pcc

    return float(_pcc(a.float(), b.float()))


# ---------------------------------------------------------------------------------------------------------------
BLOCKS = (1, 4, 7, 2)  # test_section's blocks; the source rows of their sections: 0, 0, 3, 6
# test_section's gates (spec section 10): z against the control with the keys' 5-bit cut on every row; against the
# fp32 reference only at 6 layers or fewer (at 78 the cut alone takes it to 0.997: reported, WP9 prices the loss)
KEY_BITS = C.KEY_BITS
GATE_CTRL, GATE_FP32 = 0.999, 0.997
GATE_FP32_ON = LAYERS <= 6
# test_section's model: one frame (8,192 positions) while its positions (HISTORY + the blocks) fit in it
SECTION_POSITIONS = 8192 if HISTORY + sum(BLOCKS) <= 8192 else MAX_POSITIONS


@galaxy
@board_or_mock
@weights
@pytest.mark.timeout(0)
@pytest.mark.parametrize("count", ["1", "all"])
def test_section(mesh_device, count):
    n_wanted = 1 if count == "1" else None
    model, ds = build(mesh_device, keep=is_mock(), count=n_wanted, max_positions=SECTION_POSITIONS)
    dr = model.drafter
    label = f"[{LAYERS} layers, {dr.n} draft layer(s) on {list(dr.paired)}]"
    assert dr.l1_added == 0, f"the draft section allocated {dr.l1_added} B of L1 a core (spec R6)"
    # (the backbone at its checkpoint's eps: the preview 1e-6 in the mechanical configuration, tencent/Hy4 1e-5;
    # the draft layers at the drafter's 1e-5)
    assert model.latent_eps == model.checkpoint.latent_eps and dr.latent_eps == 1e-5, (model.latent_eps, dr.latent_eps)
    assert model.stamp["latent_eps"] == {"backbone": model.latent_eps, "draft": dr.latent_eps}, model.stamp
    prompt = tokens_of(HISTORY + 16, 11)
    if is_mock():
        with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
            bonus = history(model, prompt, 9)  # (a 7-row pass and two of one row)
            x = torch.zeros(ROWS, 6144)
            block_pass(model, bonus, 9, [5, 6, 7], section=(x, 0))
            ds.keep.launch()
        budget = LB.report(mesh_device, buffers, S.worker_l1())
        logger.info(
            f"HY4_DF5 section {label}: built and every program of a pass with the section compiled on the mock "
            f"({buffers.count} programs; the section's {len(dr.programs())}); L1 tensors {model.st.l1_bytes()} B a core "
            f"(the section +{dr.l1_added} B; with the keep); the bench form on the draft ring: {budget}"
        )
        assert budget["margin"] >= 0, budget
        close(model)
        return
    # ---- the board: z of blocks of 1, 4, 7 rows against the host control
    # First the history and every device read the comparison makes, once (the latent store through the mesh
    # composer, the snapshots, h, z, the BLOCK page, the drop counter): a read that fails then fails before the host
    # control's load (136 s at 6 layers), not behind it.
    T = __import__("time").perf_counter
    t0 = T()
    bonus = history(model, prompt, HISTORY)
    t_hist = T() - t0
    t0 = T()
    image = SE.store_image(model)
    rows0 = SE.store_rows(model, 0, dr.paired[0], range(HISTORY), image=image)
    del image
    picks0 = [ds.snapshots.selection(list(ds.snapshots.layers).index(l), row=0) for l in dr.paired]
    h0 = model.read_hidden()[0].float()
    z0, block0, drops0 = dr.read_z(), dr.read_block(model.root), dr.drops()
    assert tuple(rows0.shape) == (HISTORY, 576) and tuple(z0.shape) == (ROWS, 6144) and len(block0) == 16
    assert tuple(h0.shape) == (6144,) and len(drops0) == mesh_device.get_num_devices(), (tuple(h0.shape), drops0)
    logger.info(
        f"HY4_DF5 {label}: history of {HISTORY} in {t_hist:.0f} s; the device reads in {T() - t0:.1f} s (the store's "
        f"rows of layer {dr.paired[0]}: {int(torch.isfinite(rows0).all(dim=1).sum())} of {HISTORY} finite, "
        f"{int((rows0 != 0).any(dim=1).sum())} not zero; the source row's picks {[len(p) for p in picks0]}; drop "
        f"counter {sorted(set(drops0))})"
    )
    # (every history position of the paired layer's slot was appended by the backbone: a row of zeros would say
    # store_rows reads another place than the append wrote; checked here, before the control's load)
    zero = [p for p in range(HISTORY) if not bool((rows0[p] != 0).any())]
    assert not zero, f"the store's rows of layer {dr.paired[0]} at positions {zero[:8]} .. ({len(zero)}) are zeros"
    source = dr.source
    t0 = T()
    ref, ctrl, folded = host_control(source)
    logger.info(f"HY4_DF5 host control loaded in {T() - t0:.0f} s")
    pack = C.latent_pack(model.st.a.append, model.st.a.latent_scale)
    a, src, failed = HISTORY, 0, []
    topk = source.cfg.target_index_topk
    for W in BLOCKS:
        # what the section reads: the source row's picks (the snapshots of the pass before) and h of that row
        picks = [ds.snapshots.selection(list(ds.snapshots.layers).index(l), row=src) for l in dr.paired]
        h = model.read_hidden()[src].float()
        x = torch.zeros(ROWS, 6144)
        x[:W] = folded.block_input(bonus, h, W)
        x = C.bf16(x)
        scratch, stores = {}, []

        def after(name):
            # behind Z, before the verify rewrites the block's positions: ONE read of the store (the whole latent
            # store, through the mesh composer: store_image) gives the scratch rows as the draft layers left them and
            # the history rows 0 .. a - 1 the draft layers read (the verify behind writes positions a .. a + W - 1
            # only)
            if name == "z":
                image = SE.store_image(model)
                for i, layer in enumerate(dr.paired):
                    scratch[i] = SE.store_rows(model, 0, layer, range(a, a + W), image=image)
                    s = torch.full((a + W, 576), float("nan"))
                    s[:a] = SE.store_rows(model, 0, layer, range(a), image=image)
                    stores.append(s)

        drafts = tokens_of(W - 1, 100 + a)
        ids, acc = block_pass(model, bonus, a, drafts, section=(x, src), after=after)
        # (a probed pass: DecodeModel._check_pass reads no status behind it; read here, a block at a time)
        st_ = model.status()
        if st_:
            failed.append(f"W {W} at {a}: status {str(st_)[:200]}")
        if len(stores) != dr.n:
            failed.append(f"W {W} at {a}: no probe behind Z (the section did not run)")
            break
        z_dev = dr.read_z()[:W]
        positions = torch.arange(a, a + W)
        indices = D.block_indices(source.cfg, picks, a, W)  # (one list a draft layer: spec 1.4)
        rec = []
        z_k5 = C.z_control(ctrl, x[:W], positions, stores, indices, pack, dr.n, key_bits=KEY_BITS)
        z_ctrl = C.z_control(ctrl, x[:W], positions, [s.clone() for s in stores], indices, pack, dr.n, rec)
        z_ref = C.z_control(ref, x[:W], positions, [s.clone() for s in stores], indices, None, dr.n)
        r6 = lambda v: [round(u, 6) for u in v]
        rows_k5 = [pcc(z_dev[r], z_k5[r]) for r in range(W)]
        rows_ctrl = [pcc(z_dev[r], z_ctrl[r]) for r in range(W)]
        rows_ref = [pcc(z_dev[r], z_ref[r]) for r in range(W)]
        rows_k5r = [pcc(z_k5[r], z_ref[r]) for r in range(W)]
        sc = [pcc(scratch[i], pack(rec[i].latent)) for i in range(dr.n)]
        logger.info(
            f"HY4_DF5 z {label} block of {W} at {a} (source row {src}, history {[len(p) for p in picks]}): PCC by row "
            f"device / control+K{KEY_BITS} {r6(rows_k5)} (gate {GATE_CTRL}), device / control {r6(rows_ctrl)}, "
            f"device / fp32 {r6(rows_ref)} ({'gate ' + str(GATE_FP32) if GATE_FP32_ON else 'reported'}), "
            f"control+K{KEY_BITS} / fp32 {r6(rows_k5r)}; scratch rows device / control's pack by layer {r6(sc)}; "
            f"verify ids {ids}, accepted {acc}"
        )
        if min(rows_k5) < GATE_CTRL:
            failed.append(f"W {W}: z / control+K{KEY_BITS} {min(rows_k5):.6f}")
        if GATE_FP32_ON and min(rows_ref) < GATE_FP32:
            failed.append(f"W {W}: z / fp32 {min(rows_ref):.6f}")
        if a - 1 >= topk and any(len(p) != topk for p in picks):  # (a choice, not every position below a)
            failed.append(f"W {W} at {a}: the source row's picks {[len(p) for p in picks]}, not {topk} each")
        # the next block: every draft taken as accepted (whatever the verify said; the conversation then holds the
        # drafts, as the verify's rows wrote them), so that its source row is this block's LAST row: src = W - 1
        # (0, 0, 3, 6 for blocks of 1, 4, 7, 2), and the section reads a snapshot row other than 0
        bonus, a, src = ids[W - 1], a + W, W - 1
    drops = dr.drops()
    status = model.status()
    logger.info(f"HY4_DF5 {label}: drop counter by chip {drops}; status {str(status)[:300] or 'at rest'}")
    if any(drops) or status:
        failed.append(f"drops {drops}, status {str(status)[:200]}")
    close(model)
    assert not failed, "; ".join(failed)


# ---------------------------------------------------------------------------------------------------------------
E1_PHASES = (  # (bind the conversation's row 0 at, blocks of W rows behind it): below 2,048, across it, across 8,192
    (None, (7, 7, 4)),
    (2044, (7, 7)),
    (8188, (7, 7)),
)


def e1_run(model, with_section) -> list:
    """The same passes with or without the section: logits of every verify pass."""
    prompt = tokens_of(64, 21)
    bonus = history(model, prompt, SHORT)
    a, src, out = SHORT, 0, []
    g = torch.Generator().manual_seed(22)
    for start, widths in E1_PHASES:
        if start is not None:  # (a jump: the positions between were never written by either run)
            a = start
        for W in widths:
            x = (0.02 * torch.randn(ROWS, 6144, generator=g)).to(torch.bfloat16).float()
            drafts = tokens_of(W - 1, 1000 + a)
            ids, acc = block_pass(model, bonus, a, drafts, section=(x, src) if with_section else None)
            out.append((a, W, model.read_logits()[:W].clone()))
            bonus, a, src = ids[acc], a + acc + 1, acc
    return out


@galaxy
@board_only
@weights
@pytest.mark.timeout(0)
def test_e1(mesh_device):
    """The run without the section is a model WITHOUT a drafter (build(drafter=False): no draft layers, sites, BLOCK
    page or z; the same state); the one with it runs the section in front of every verify pass. One model at a time:
    the first is dropped and collected before the second is built (close() frees no tensor)."""
    runs = {}
    for with_section in (False, True):
        model, ds = build(mesh_device, drafter=with_section)
        runs[with_section] = e1_run(model, with_section)
        drops = model.drafter.drops() if with_section else None
        close(model)
        del model, ds
        gc.collect()
    same = [bool(torch.equal(p[2], q[2])) for p, q in zip(runs[False], runs[True])]
    where = [(p[0], p[1]) for p in runs[False]]
    logger.info(
        f"HY4_DF5 E1 [{LAYERS} layers]: the verify's logits bit-equal with and without the draft section, by pass "
        f"(position, rows) {list(zip(where, same))}; drop counter {drops}"
    )
    assert where == [(p[0], p[1]) for p in runs[True]], "the two runs ran other passes"
    assert all(same)


# ---------------------------------------------------------------------------------------------------------------
@galaxy
@board_only
@weights
@pytest.mark.timeout(0)
def test_timing(mesh_device):
    model, ds = build(mesh_device)
    dr = model.drafter
    prompt = tokens_of(SHORT + 8, 31)
    bonus = history(model, prompt, SHORT)
    x = C.bf16(0.02 * torch.randn(ROWS, 6144))
    block_pass(model, bonus, SHORT, tokens_of(6, 32), section=(x, 0))
    a = SHORT + 1
    # every row bound to the conversation (history() leaves row 7 without one): the 8 live rows below run positions
    # a .. a + 7 of it, and an unbound live row would read through unmapped frame-table entries
    model.set_tables([model.identity_frames(0)] * ROWS)
    st = model.st
    times = {}
    for live in (8, 1):  # (the section's rows by the positions page: an idle row appends nothing and reads nothing)
        st.set_positions([a + r if r < live else IDLE for r in range(ROWS)])
        dr.set_block([0] * live + [None] * (ROWS - live), [a] * ROWS)
        times[live] = dr.time(20, "section")
    t_z = dr.time(20, "z")
    # t_snap: one snapshot copy (state.py Snapshots.copy_program: the cut's table into snapshot i on every chip, DRAM
    # to DRAM, no semaphore: replayed alone), as the pass runs it behind the paired layer's cut
    snap = next(s.snap for s in st.layers if getattr(s, "snap", None) is not None)
    t_snap = dr.time(20, "snap", programs=[("snap", *snap)])
    n = dr.n
    t_row = (times[8] - times[1]) / (7 * n)
    t_layer = (times[1] - t_z) / n - t_row
    # (every wait of these kernels is bounded: a replay whose counts do not balance leaves a status and a wrong time)
    status, drops = model.status(), dr.drops()
    logger.info(
        f"HY4_DF5 timing [{LAYERS} layers, {n} draft layers]: the section {times[8]:.3f} ms with 8 live rows, "
        f"{times[1]:.3f} ms with 1; Z alone {t_z:.3f} ms -> t_layer {t_layer:.4f} ms, t_row {t_row:.5f} ms; "
        f"t_snap {t_snap:.4f} ms (spec 3.9: t_layer <= 0.24, t_row 0.0135, t_snap ~0.04); drop counter {drops}; "
        f"status {str(status)[:200] or 'at rest'}"
    )
    close(model)
    assert not status and not any(drops), f"drops {drops}, status {str(status)[:300]}"


# ---------------------------------------------------------------------------------------------------------------
def digests(model, states, coords) -> dict:
    """{(program name, coord): (text, args)} of the layers' programs (program_digest.describe)."""
    from models.experimental.hy4_preview.fused.common.program_digest import describe

    out = {}
    for state in states:
        for name, _, desc in model.st.layer_programs(state, post=True):
            for c in coords:
                mc = ttnn.MeshCoordinate(*c)
                text, args, _ = describe(desc[ttnn.MeshCoordinateRange(mc, mc)])
                out[(f"{name}[{state.key}]", c)] = (text, args)
    return out


def kernel_marks(desc, coord):
    """(the append compute kernel's compile-time words, HY4P_NORM_EPS values, SM_SOURCE present, the reader's common
    runtime arguments) of one chip's program."""
    mc = ttnn.MeshCoordinate(*coord)
    prog = desc[ttnn.MeshCoordinateRange(mc, mc)]
    words, norm, source, reader = set(), set(), False, None
    for k in prog.kernels:
        src = str(k.kernel_source)
        if src.endswith("attn_append_compute.cpp"):
            words |= {int(v) for v in k.compile_time_args}
        norm |= {str(v) for d, v in k.defines if str(d) == "HY4P_NORM_EPS"}
        source |= any(str(d) == "SM_SOURCE" for d, _ in k.defines)
        if src.endswith("sm_reader.cpp"):
            reader = [int(v) for v in k.common_runtime_args]
    return words, norm, source, reader


@galaxy
@mock_only
@weights
@pytest.mark.timeout(0)
def test_r5_descriptors(mesh_device):
    bits = lambda e: int.from_bytes(np.float32(e).tobytes(), "little")
    coords = [(0, 0), (0, 1), (3, 2)]
    plain, plain_ds = build(mesh_device, drafter=False)
    without = digests(plain, plain.st.layers, coords)
    close(plain)
    del plain, plain_ds  # (dropped before the second build: its L1 tensors then lie where the first model's did)
    gc.collect()
    model, ds = build(mesh_device)
    dr = model.drafter
    backbone = model.st.layers[: model.layers]
    before = digests(model, backbone, coords)
    section = dr.programs()
    after = digests(model, backbone, coords)
    differ = [k for k in before if before[k] != after[k]]
    # against the model without a drafter (built first, dropped before this one: the same L1 layout): the text
    # (sources, defines, compile-time words, CBs: L1 addresses among them) equal as it is, nothing masked; the
    # arguments (common runtime arguments, CB buffer addresses) may differ only by DRAM relocations: the drafter's
    # DRAM tensors move later allocations, so a word that differs must differ by ONE constant for its (program kind,
    # place in the arguments) over every layer and chip
    text_differ = [k for k in before if before[k][0] != without[k][0]]
    if os.environ.get("HY4_DF5_SHOW"):
        for k in text_differ[:2]:
            a_, b_ = json.loads(before[k][0]), json.loads(without[k][0])
            logger.info(f"HY4_DF5 text differs {k}: {[(x, y) for x, y in zip(a_, b_) if x != y][:2]}")
    args_differ = [k for k in before if before[k][1] != without[k][1]]
    shifts, shapeless = {}, []
    for k in args_differ:
        a_, b_ = json.loads(before[k][1]), json.loads(without[k][1])
        if len(a_) != len(b_) or any(x[0] != y[0] or len(x[1:]) != len(y[1:]) for x, y in zip(a_, b_)):
            shapeless.append(k)
            continue
        kind = re.sub(r"\[[^\]]*\]", "", k[0])
        for i, (x, y) in enumerate(zip(a_, b_)):
            xs = x[1] if isinstance(x[1], list) else x[1:]
            ys = y[1] if isinstance(y[1], list) else y[1:]
            if len(xs) != len(ys):
                shapeless.append(k)
                continue
            for j, (u, v) in enumerate(zip(xs, ys)):
                if u != v:
                    if u is None or v is None:
                        shapeless.append(k)
                    else:
                        shifts.setdefault((kind, x[0], i, j), set()).add(int(u) - int(v))
    not_constant = {key: sorted(d) for key, d in shifts.items() if len(d) != 1}
    # the eps and the selection form, read back from the descriptors
    marks = {}
    for name, _, desc in section:
        if name.startswith(("p1", "p2")):
            marks[name] = kernel_marks(desc, (0, 0))
    for state in backbone:
        for name, _, desc in model.st.layer_programs(state, post=True):
            if name in ("p1", "p2"):
                marks[f"{name}[{state.key}]"] = kernel_marks(desc, (0, 0))
    bad = []
    # (the eps of each group from the model: the backbone's is its checkpoint's, the draft layers' the drafter's; the
    # query group carries HY4P_NORM_EPS for any eps but the kernels' own 1e-6; the other group's eps word must be
    # absent only when the two differ: on tencent/Hy4 both are 1e-5)
    eps_of = {True: dr.latent_eps, False: model.latent_eps}
    define = lambda e: set() if e == 1e-6 else {f"{e:.9g}f"}
    for name, (words, norm, source, reader) in marks.items():
        draft = "[d" in name
        if name.startswith("p1"):
            want_eps, other = bits(eps_of[draft]), bits(eps_of[not draft])
            if want_eps not in words or (other != want_eps and other in words) or norm != define(eps_of[draft]):
                bad.append((name, "eps", sorted(norm)))
        else:
            if source != draft:
                bad.append((name, "source form", source))
            if draft:
                i = int(name.split("[d")[1].rstrip("]"))
                snap = ds.snapshots.tables[list(ds.snapshots.layers).index(dr.paired[i])]
                dev = ttnn.get_device_tensors(snap)[0].buffer_address()
                if reader is None or reader[1] != dev:
                    bad.append((name, "sel is not the snapshot", reader[:3] if reader else None))
    logger.info(
        f"HY4_DF5 R5 [{LAYERS} layers, {dr.n} draft layers]: {len(before)} backbone (program, chip) descriptors built "
        f"after the section's equal those built before it: {not differ} ({len(differ)} differ); against a model "
        f"without a drafter: text {len(text_differ)} differ (nothing masked), arguments {len(args_differ)} differ, by "
        f"constant DRAM shifts {[(key, next(iter(d))) for key, d in shifts.items() if len(d) == 1]}, other "
        f"differences {len(shapeless) + len(not_constant)} {list(not_constant.items())[:4]}; eps / source form "
        f"of {len(marks)} P1 / P2 descriptors as wanted: {not bad} {bad[:4]}"
    )
    close(model)
    assert not differ and not text_differ and not bad, (differ[:4], text_differ[:4], bad[:4])
    assert not shapeless and not not_constant, (shapeless[:4], list(not_constant.items())[:4])


@galaxy
@mock_only
@weights
@pytest.mark.timeout(0)
def test_keep_shares(mesh_device):
    from models.experimental.hy4_preview.fused.model.program import Stack

    model, ds = build(mesh_device, keep=True)
    out = os.environ["HY4_DFLY2_WEIGHTS"]
    halves = WT.load_halves(mesh_device, out, model.drafter._want())
    before = model.st.l1_bytes()
    progs = [ds.keep.half(halves[name]) for name in ("gate_hidden", "up_hidden", "down")]
    added = model.st.l1_bytes() - before
    Stack.launch([("half", io, desc) for io, desc in progs])
    logger.info(
        f"HY4_DF5 the keep's parameter page and go words shared by G_h', U_h', D: L1 a core +{added} B "
        f"({model.st.l1_bytes()} B); three hidden halves compiled on the mock"
    )
    close(model)
    assert added == 0


# ---------------------------------------------------------------------------------------------------------------
SERVING_RING = int(os.environ.get("HY4_RING_EXTRA", "0"))
serving = pytest.mark.parametrize(
    "device_params, mesh_device",
    [
        (
            dict(
                pb.device_params(),
                trace_region_size=TRACE_REGION,
                worker_l1_size=worker_l1_size(SERVING_RING),
            ),
            MESH,
        )
    ],
    indirect=True,
    ids=["8x4-serving"],
)


@serving
@mock_only
@weights
@pytest.mark.timeout(0)
def test_serving_l1(mesh_device):
    """The serving form (PrefillDecodeModel, workbench + pool, the default ring) with the draft section and the
    drafter's state (snapshots and the keep, attached inside the build): its warm-up passes, the section and the
    keep compiled; the L1 budget reported (spec R6)."""
    from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as TS
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel, stack_eps_differs
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    if stack_eps_differs():  # (the serving form needs the prefill stack's eps to be the checkpoint's)
        pytest.skip(stack_eps_differs())
    made = {}

    def attach(pdm):
        model = pdm.dm
        stream, _ = TS.fusion_half(mesh_device)
        before = model.st.l1_bytes()
        ds = S.DraftState(model, stream)
        assert ds.attach() == list(model.drafter.paired)
        made.update(ds=ds, l1=(before, model.st.l1_bytes()))

    full = sum(PP.is_full(n) for n in range(LAYERS))
    lat = fr.Kind("latent", LAYERS, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    stores = tuple(
        kv_device.allocate(mesh_device, fr.Store(kind, 1, TS.SERVING_SEQ // fr.FRAME_TOKENS).geometry, 1)
        for kind in (lat, idx)
    )
    kw = dict(layers=LAYERS, max_positions=TS.SERVING_SEQ, dfly=True, keep_logits=True, mlp_split=SPLIT)
    PrefillDecodeModel.on_decode_built = staticmethod(attach)
    try:
        with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
            pdm = PrefillDecodeModel(mesh_device, stores=stores, pool_frames=16, drafter=SE.Drafter(), **kw)
            model = pdm.dm
            model.drafter.launch()
            made["ds"].keep.launch()
    finally:
        PrefillDecodeModel.on_decode_built = None
    budget = LB.report(mesh_device, buffers, worker_l1_size(SERVING_RING))
    dr = model.drafter
    logger.info(
        f"HY4_DF5 serving form [{LAYERS} layers, {dr.n} draft layers, ring extra {SERVING_RING}]: the decode model "
        f"{made['l1'][0]} B a core, with the drafter's state {made['l1'][1]} B, the section +{dr.l1_added} B; "
        f"{buffers.count} programs compiled; budget {budget}"
    )
    pdm.close()
    assert dr.l1_added == 0 and budget["margin"] >= 0, budget


# ---------------------------------------------------------------------------------------------------------------
from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as _TS  # noqa: E402


@_TS.serving
@board_or_mock
@weights
@pytest.mark.timeout(0)
def test_drops_survive(mesh_device):
    """R1 / U10 for the drop counter (spec 3.5): the serving form (PrefillDecodeModel, workbench + pool, the default
    ring, the trace region of one prefill stack: test_state_board.py's mesh) with the draft section. The counter's
    DRAM page is made by Drafter.build, so it lies inside the decode side's range (PrefillDecodeModel's reserve.close
    asserts every decode-side DRAM buffer is; checked here once more) and exists before the captures. Board: marks
    host-written into every chip's counter, a prefill pass in the workbench and two KV copies, the marks read back
    unchanged; the counter is set back to 0. Mock: the place only."""
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import DRAFTER_MB

    dr = SE.Drafter()
    pdm, ds, paired, _ = _TS.build_serving(mesh_device, drafter=dr, layers=LAYERS, split=SPLIT)
    model = pdm.dm
    label = f"[{LAYERS} layers, {dr.n} draft layers on {list(paired)}, the serving form]"
    try:
        sm = model.st.a.sm
        page = sm.source_drops
        assert page is not None, "the drop counter's page: made by Drafter.build"
        address = int(page.buffer_address())
        lo, hi = pdm.reserve.address, pdm.reserve.address + pdm.reserve.size
        inside = lo <= address < hi
        logger.info(
            f"HY4_DF5 drop counter {label}: DRAM page at {address} (bank address), the decode range [{lo}, {hi}): "
            f"inside {inside}; the draft section's DRAM {dr.dram_added >> 20} MiB a chip (DRAFTER_MB "
            f"{DRAFTER_MB})"
        )
        assert inside
        if is_mock():
            return
        chips = mesh_device.get_num_devices()
        marks = [0xD5A00000 + c for c in range(chips)]
        sm.write_source_drops(marks)
        assert [sm.read_source_drops(c) for c in range(chips)] == marks
        g = torch.Generator().manual_seed(6)
        prompt = [int(v) for v in torch.randint(100, 100_000, (300,), generator=g)]
        pdm.prefill_bench(prompt, 0, 256)
        pdm.copy_out([(0, 9)])
        pdm.copy_pool([(9, 10)])
        after = [sm.read_source_drops(c) for c in range(chips)]
        same = [a == b for a, b in zip(after, marks)]
        sm.write_source_drops([0] * chips)
        logger.info(
            f"HY4_DF5 R1 drop counter {label}: across a prefill pass and two KV copies the marks are unchanged on "
            f"{same.count(True)} of {chips} chips (read {[hex(v) for v in after[:4]]} ..); set back to 0"
        )
        assert all(same), [hex(v) for v in after]
    finally:
        pdm.close()
