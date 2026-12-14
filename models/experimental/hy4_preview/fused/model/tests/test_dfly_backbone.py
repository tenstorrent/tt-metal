# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DFly2 backbone form of the decode model (DecodeModel(dfly=True); spec hy4_specs/dfly2_device_spec.md WP1):
no MTP layer, verify blocks of up to 7 rows, the walk in the DFly2 form (walk.py DflyWalkDriver, kernels/embed_hub.cpp
HY4_IN_WALK == 2), the latent norms' eps as an argument, the M-RoPE delta word in the step pages.

    HY4_MOCK=1 HY4_DM_PACK=1 HY4_IN_SHARDED=1 [HY4_DM_WALK=1] pytest <this file>     (builds and compiles; nothing runs)

On the mock: the model is built and every program of a pass is compiled (IN with the DFly2 walk when HY4_DM_WALK=1,
the step kernel with the delta word, the layers' programs with the latent eps given, HEAD): a plain pass, a
host-written pass of one block of 7 rows (its rows 1 .. 6 DRAFT rows fed from the draft page with the walk; host
tokens without), and the L1 the model's tensors take. On the board (not run in WP1's host / mock stage): a block of 7
host-fed rows gives the ids of the same positions fed one a pass, and the walk's committed tokens are plain greedy's
with oracle and wrong drafts through DRAFT rows.

    HY4_DFB_LAYERS (6) HY4_DFB_SPLIT (tp8g4) HY4_DFB_EPS (1e-5; "preview": the default, the checkpoint's: 1e-6 on
    the preview, 1e-5 on tencent/Hy4)
Both checkpoints (hy4_backbone_decode_spec.md 3.3): what is the preview's alone (its eps 1e-6 and no HY4P_NORM_EPS
in test_preview_form_unchanged) is asserted on the preview only; test_dfly_workbench_and_pool builds a
PrefillDecodeModel on either checkpoint (the prefill stack's eps is the checkpoint's) and skips only if the two
derivations of it disagree.
Lines start with HY4_DFB.
"""

import os

import pytest
from loguru import logger

from models.experimental.hy4_preview.checkpoint import checkpoint
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.fused.model.decode_model import DecodeModel
from models.experimental.hy4_preview.fused.model.program import is_mock, worker_l1_size
from models.experimental.hy4_preview.fused.mtp import plan as P
from models.experimental.hy4_preview.tt import prefill_bridge as pb

MESH = (8, 4)
LAYERS = int(os.environ.get("HY4_DFB_LAYERS", "6"))
SPLIT = os.environ.get("HY4_DFB_SPLIT", "tp8g4")
EPS = os.environ.get("HY4_DFB_EPS", "1e-5")
TRACE_REGION = 64 << 20
galaxy = pytest.mark.parametrize(
    "device_params, mesh_device",
    [(dict(pb.device_params(), trace_region_size=TRACE_REGION, worker_l1_size=worker_l1_size()), MESH)],
    indirect=True,
    ids=["8x4"],
)


class DBlock:
    """A block in the terms of DecodeModel.decode_blocks / DflyWalkDriver (walk.py)."""

    def __init__(self, rows, token, position, drafts=(), want=0, start=0, last=-1, src=-1):
        self.rows, self.token, self.position, self.drafts = tuple(rows), int(token), int(position), tuple(drafts)
        self.want, self.start, self.last, self.src = int(want), int(start), int(last), src


@galaxy
def test_dfly_backbone(mesh_device):
    walked = os.environ.get("HY4_DM_WALK", "0") == "1"
    eps = None if EPS == "preview" else float(EPS)
    model = DecodeModel(
        mesh_device,
        layers=LAYERS,
        max_positions=8192,
        trace=True,
        mlp_split=SPLIT,
        tables=True,
        shard_tables=True,
        dfly=True,
        latent_eps=eps,
    )
    label = f"[{LAYERS} layers, {SPLIT}, latent eps {model.latent_eps}, walk {'on' if walked else 'off'}]"
    assert model.dfly and not model.mtp and model.walk == walked and model.max_block == P.MAX_WIDTH == 7
    assert model.cache_layers == LAYERS and model.stamp["latent_slots"] == LAYERS, model.stamp
    ck = checkpoint()
    foreign = {"latent_eps_foreign": True} if model.latent_eps != ck.latent_eps else {}
    assert model.stamp == {"form": "dfly2", "rope_pairing": "interleaved", "latent_eps": model.latent_eps,
                           "latent_slots": LAYERS, "model": ck.stamp(), "latent_scale": None, **foreign}  # fmt: skip
    assert model.st.a.latent_eps == model.latent_eps and model.st.a.kv_norm_eps == model.latent_eps
    assert model.sin is not None and model.sin.deltas == [0] * 8, "the step pages carry the rows' RoPE deltas"
    if walked:
        assert isinstance(model.wd, W.DflyWalkDriver) and model.rpack.slots == 3
    from models.experimental.hy4_preview.fused.dfly2.tests import l1_budget as LB

    model.set_tables([model.identity_frames(r) for r in range(8)])
    # pass 1: plain, one row a conversation (compiles every program of the pass)
    for r in range(8):
        model.bind_row(r, 0)
    with LB.ProgramBuffers(tuple(mesh_device.shape)) as buffers:
        model.step([11 + r for r in range(8)], [0] * 8)
    budget = LB.report(mesh_device, buffers, worker_l1_size()) if is_mock() else LB.report(mesh_device)
    # pass 2: one block of 7 rows on conversation 0's frames (every row bound to the same frame list)
    frames = model.identity_frames(0)
    model.set_tables([frames] * 7 + [model.identity_frames(7)])
    model.set_rope_deltas([0] * 8)
    if walked:
        model.set_draft_page([0] + [200 + j for j in range(1, 7)] + [0])
        block = DBlock(range(7), 21, 1, (), 6, 0, 100, src=0)
        written, write = [], model.walk_write

        def recording(blocks, tokens, positions, page, forced, rows, source=None):
            written.append((list(page), list(forced), list(source)))
            return write(blocks, tokens, positions, page, forced, rows, source=source)

        model.walk_write = recording
        out = model.decode_blocks_walk([block], ahead=True)
        model.walk_write = write
        c = model.walk_stats()
        assert len(out) == 1 and out[0][2] == () and not model.in_flight and c["host"] == 1, (out, c)
        # the host-written pass as queued: row 0 the host's token, rows 1 .. 6 DRAFT rows (their tokens the draft
        # page's), every row of the block with its source row 0, row 7 idle
        # (the pages the host wrote; the host's copy of the forced page is cleared behind the pass that took it)
        ((page, forced, source),) = written
        assert forced[:8] == [W.FORCED | 21] + [W.DRAFT] * 6 + [W.FORCED], forced
        assert source[:8] == [0] * 7 + [W.NONE], source
        assert page[8:16] == list(range(1, 8)) + [W.IDLE], page
        assert model._draft_page[1:7] == [200 + j for j in range(1, 7)], model._draft_page
    else:
        out = model.decode_blocks([DBlock(range(7), 21, 1, tuple(200 + j for j in range(1, 7)), 6)])
        assert len(out) == 1 and out[0][2] == ()
    logger.info(
        f"HY4_DFB {label}: built and {'compiled on the mock' if is_mock() else 'run'}: {len(model.programs) + 2} "
        f"programs a pass, a block of 7 rows; L1 tensors {model.st.l1_bytes()} B per core; stamp {model.stamp}; "
        f"the L1 budget on the RING_EXTRA ring (the first pass's programs) {budget}"
    )


@galaxy
def test_preview_form_unchanged(mesh_device):
    """The same build without dfly (the preview's form: the walk of the MTP form, kernels/embed_hub.cpp HY4_IN_WALK
    == 1; the step kernel without the delta word; the checkpoint's latent eps: on the preview 1e-6 and no
    HY4P_NORM_EPS, on tencent/Hy4 1e-5 and HY4P_NORM_EPS 1e-05f): built and compiled as
    before, with a pass of a block of 2 rows through the MTP form's walk when HY4_DM_WALK=1."""
    walked = os.environ.get("HY4_DM_WALK", "0") == "1"
    model = DecodeModel(
        mesh_device, layers=LAYERS, max_positions=8192, trace=True, mlp_split=SPLIT, tables=True, shard_tables=True
    )
    ck = checkpoint()
    assert not model.dfly and model.stamp["form"] == "plain" and model.latent_eps == ck.latent_eps
    assert model.sin.deltas is None
    # the projections' define: absent at the kernels' own 1e-6 (the preview's binaries), the checkpoint's value
    # otherwise (tencent/Hy4: 1e-05f)
    norm = [d[1] for d in model.st.a.proj_kw["defines"] if d[0] == "HY4P_NORM_EPS"]
    assert norm == ([] if ck.latent_eps == 1e-6 else [f"{ck.latent_eps:.9g}f"]), (norm, ck.latent_eps)
    if ck.family == "preview":
        assert model.latent_eps == 1e-6 and norm == []
    else:
        assert model.latent_eps == 1e-5 and norm == ["1e-05f"]
    if walked:
        assert type(model.wd) is W.WalkDriver and model.rpack.slots == 5
    model.set_tables([model.identity_frames(r) for r in range(8)])
    for r in range(8):
        model.bind_row(r, 0)
    model.step([11 + r for r in range(8)], [0] * 8)
    if walked:
        model.set_tables([model.identity_frames(0)] * 2 + [model.identity_frames(r) for r in range(2, 8)])
        out = model.decode_blocks_walk([DBlock((0, 1), 21, 1, (22,), 3, 0, 100)], ahead=True)
        assert len(out) == 1 and model.walk_stats()["host"] == 1, (out, model.walk_stats())
    logger.info(
        f"HY4_DFB the preview's form [{LAYERS} layers, walk {'on' if walked else 'off'}]: built and "
        f"{'compiled on the mock' if is_mock() else 'run'}; L1 tensors {model.st.l1_bytes()} B per core"
    )


@galaxy
@pytest.mark.timeout(0)
def test_dfly_workbench_and_pool(mesh_device):
    """PrefillDecodeModel(dfly=True) in the workbench + pool form (on the mock: the workbench's two tensors handed in,
    no prefill stack): the pool's frames have the workbench's latent slots (no MTP slot), the decode model is the
    DFly2 form with the latent eps given, and a block of up to 7 rows is what decode_blocks takes."""
    from models.experimental.hy4_preview.fused.kv_store import device as kv_device
    from models.experimental.hy4_preview.fused.kv_store import frames as fr
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import PrefillDecodeModel
    from models.experimental.hy4_preview.fused.projections import prepare as PP

    if not is_mock():
        pytest.skip("the board's form of this needs the prefill stack: WP1's board stage")
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import stack_eps_differs

    if stack_eps_differs():  # (the stack's eps and the checkpoint's disagree: no PrefillDecodeModel)
        pytest.skip(stack_eps_differs())
    max_seq = 32768
    full = sum(PP.is_full(n) for n in range(LAYERS))
    lat = fr.Kind("latent", LAYERS, fr.LATENT.width, fr.LATENT.shard_bytes, fr.LATENT.row_stride)
    idx = fr.Kind("index", full, fr.INDEX.width, fr.INDEX.shard_bytes, 0)
    bench = tuple(
        kv_device.allocate(mesh_device, fr.Store(kind, 1, max_seq // fr.FRAME_TOKENS).geometry, 1)
        for kind in (lat, idx)
    )
    from models.experimental.hy4_preview.fused.model.prefill_decode_model import prefill_latent_eps

    kw = dict(
        layers=LAYERS,
        max_positions=max_seq,
        mlp_split=SPLIT,
        stores=bench,
        pool_frames=16,
        shard_tables=True,
        dfly=True,
    )
    # spec 4.3: the decode side's latent eps must be the prefill stack's (the checkpoint's): the other checkpoint's
    # value is refused at the start, before anything is allocated
    ck = checkpoint()
    assert prefill_latent_eps() == ck.latent_eps
    other = 1e-5 if ck.latent_eps == 1e-6 else 1e-6
    with pytest.raises(AssertionError, match="spec 4.3"):  # allow-pytest.raises: the constructor's own check
        PrefillDecodeModel(mesh_device, latent_eps=other, **kw)
    eps = None if EPS == "preview" else float(EPS)
    if eps is not None and eps != prefill_latent_eps():
        eps = None  # (the stack's value: the only one the workbench + pool form takes today)
    model = PrefillDecodeModel(mesh_device, latent_eps=eps, **kw)
    try:
        dm = model.dm
        assert model.dfly and dm.dfly and model.max_block == 7 and model.walk == dm.walk
        assert dm.cache_layers == LAYERS and dm.lat_store.kind.layers == LAYERS, (dm.cache_layers, dm.lat_store.kind)
        assert all(st.kind.layers == k.layers for (_, st), k in zip(model.bench, (lat, idx)))
        assert dm.latent_eps == model.stack_latent_eps == ck.latent_eps
        logger.info(
            f"HY4_DFB the workbench + pool form [{LAYERS} layers, walk {'on' if dm.walk else 'off'}]: built on the "
            f"mock, pool {model.pool_frames} frames of {dm.lat_store.kind.layers} latent slots; stamp {dm.stamp}"
        )
    finally:
        model.close()
