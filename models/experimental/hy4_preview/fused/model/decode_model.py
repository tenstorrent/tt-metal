# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview decode on the 8x4 mesh that generates from an EMPTY context (PLAN.md section 54):

    model = DecodeModel(mesh_device, layers=78)
    model.reset_row(r)                                # row r's conversation starts empty: its next position is 0
    ids = model.step(tokens, positions)               # 8 entries each; None = an idle row

A step is ONE pass of the fused programs over the 8 token rows (program.py Stack with set_indexer, ends_fused.py):

    IN | per layer: P1 [| scan | merge | cut] | P2 | MLP | HEAD

The host gives token ids and positions and reads token ids. Nothing of the selection, the index query or the cache
comes from the host: every layer's P1 appends the row's latent row at the row's own position (its own
round-to-nearest pack: AttnLayer(append="nearest"), so NO latent_scale), a full-indexer layer's P1 also appends the
index key and writes the scan's query, the scan / merge / cut make the selection on the chips, and a shared layer
reads the selection the full layer before it left. There is no prefill stack in this form: a prompt is fed through
``step`` token by token (the caller ignores the outputs until the last prompt token).

Storage: two slot-major DRAM tensors per chip in the model's striping (position p on chip (p // 128) % 32 at stripe row
(p // 4096) * 128 + p % 128; fused/kv_store frames.py), zeroed on the device at start (the prefill stack's
DRAMZeroFill): the latent rows [8 x layers, 1, R, 656] and the index keys [8 x full layers, 1, R, 128], R = 256 x
(max_positions / 8,192) stripe rows a slot. ``reset_row`` writes nothing: a row only ever reads positions below its
own next position, and each of those was appended by one of its steps since the reset.

Per step from the host (in place, DRAM or L1 tensors the programs name): the 8 token ids, the rows' positions
(0xFFFFFFFF for an idle row: no append writes), the RoPE tiles of the positions, the scan's context lengths
(position + 1; 0 for an idle row: nothing is selected, its attention is the sink alone). An idle row still runs
through every program on token 0 and its output is dropped.

Behind the prefill stack (``stores=``): the two stores are the prefill stack's own cache tensors (its packed latent rows
and its index keys have this layout: slot = user x layers + layer, the same stripe), not allocated or zeroed here. A row
whose slots the prefill stack filled with a prompt of N tokens is taken over with ``adopt_row(row, N - 1)`` and its
first step feeds the LAST PROMPT TOKEN at position N - 1 (tt/prefill_bridge.py "What a prefill hands over": the step
rewrites row N - 1 and gives the first new token). The prefill stack's pack cuts the latent values toward zero where
this model's own append rounds, so such a model is built with ``append="truncate", latent_scale=1.0430`` (every row of a
context then has the same bias and the one scalar in the weights answers it) until the stack's pack rounds.

Through frame tables (``tables=True``): the row readers, both appends and the scan take the address of a stripe row
from fused/kv_store's frame table of the token row (128 frame bases a row, L1 tensors the host rewrites) instead of the
slot arithmetic, so the two stores are POOLS of frames of 8,192 positions and a token row serves whatever conversation
``set_tables`` binds it to: frames anywhere in the pool, in any order. The stores may then have another shape than
8 slots of ``max_positions`` (kv_store/frames.py Store): the latent store any number of slots of any capacity (one frame
a slot: a frame-major pool); the key store 8 slots of ``max_positions`` (what Stack.set_indexer and the scan take: its
stripe rows are the bound of a conversation's length), every (slot, frame) of it a pool frame. Frame f of the pool is
frame f of both stores. At start every row has the identity table of a slot-major store (row r: the frames of slot r),
under which the model is the one without tables, byte for byte.
A key store handed in with FEWER slots (K x ``max_positions``, 1 <= K < 8: the fewest that hold the pool,
kv_store/frames.py key_slots_for; PrefillDecodeModel(key_slots=)) is taken as it is: the same programs (a slot's
capacity, not the number of slots, is what the scan and the key append are built with), read through tables only;
the rows then start on pool frame r of the key store (Stack.set_indexer(key_slots=)), as they do on a frame-major
latent pool, and a row without a table must idle, as ever.

The RoPE pairing is the process's (HY4_ROPE_PAIRING, reference/attention.py rope_pairing): this checkpoint's is
"interleaved", and the constructor refuses any other (the weight streams, the tables and the stored rows' order all
follow it).
"""

from __future__ import annotations

import contextlib
import os
import time

import torch
from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.model import ends_fused as EF
from models.experimental.hy4_preview.fused.model.program import ROWS, Stack, is_mock
from models.experimental.hy4_preview.fused.projections import layout as L
from models.experimental.hy4_preview.fused.projections import prepare as PP
from models.experimental.hy4_preview.fused.sparse_mla import layout as SL
from models.experimental.hy4_preview.reference.attention import AttentionConfig, rope_cos_sin, rope_pairing
from models.experimental.hy4_preview.tt import frames

IDLE = 0xFFFFFFFF  # an idle row's position (AttnLayer.set_positions)
MERGE_TIMEOUT = 2  # fused/merges topk_merge FLAG_TIMEOUT
MESH = (8, 4)
TRACE_REGION = 64 << 20  # what the tests open the mesh with


# The longest extra of the kernel config ring the DRAFT form's L1 leaves (mtp=True with frame tables and
# set_draft_input: tensors 584,448 B a core under the MoE program's 826,752 B of buffers): 128 B less than
# program.RING_EXTRA. The replay of the trace's layout (fused/mtp/tests/test_draft_ring.py) gives the 78-layer pass
# with drafts one stalled launch of 323 for 16,192 .. 16,576 B (64 on the default ring).
DRAFT_RING_EXTRA = 16_256
# What X4 by the rows in use (fused/layer_attn AttnLayer(live=True), HY4_ATTN_LIVE=1) takes of every core's L1: the
# sender's hand-over words (256 B) and the live mask (64 B). The draft form has not a byte to spare on its longest
# ring (mtp/tests/test_block_input.py test_block_device: the MoE program's buffers end where the tensors begin), so
# with it that ring is this much shorter. On the default ring (the serving form's) 16 KB are free either way.
LIVE_L1 = 320


def ring_worker_l1(draft: bool = False) -> int:
    """ttnn.open_mesh_device(worker_l1_size=) for the fused decode: program.worker_l1_size() (the ring RING_EXTRA or
    HY4_RING_EXTRA bytes longer than the device's default); for the draft form at most DRAFT_RING_EXTRA longer
    (LIVE_L1 less with HY4_ATTN_LIVE=1)."""
    from models.experimental.hy4_preview.fused.model.program import DEFAULT_WORKER_L1, worker_l1_size

    size = worker_l1_size()
    extra = DRAFT_RING_EXTRA - (LIVE_L1 if os.environ.get("HY4_ATTN_LIVE", "0") == "1" else 0)
    return max(size, DEFAULT_WORKER_L1 - extra) if draft else size


def mesh_requirements(draft: bool = False, dfly_state: bool = False) -> dict:
    """What the 8x4 mesh must be opened with for a DecodeModel (what tests/test_decode_model.py's fixture and
    DecodeModel.open do), as data: a caller that opens the mesh itself (a vLLM plugin class) passes the same.
    Everything not named is the device's default (dispatch cores: type WORKER, axis COL, which is what
    tt_py_test_utils_common.device_params.get_updated_device_params gives on Blackhole without a
    fabric_tensix_config). worker_l1_size: fused/model/program.py worker_l1_size(): every core's kernel config ring
    16,384 B longer than the device's default (and its allocatable L1 that much shorter): with the default ring
    about every fourth launch of a pass's trace is recorded with a stall on the program before it (19 us each);
    HY4_RING_EXTRA=0 gives the default ring. draft: for a model with the draft form (mtp=True, set_draft_input):
    ring_worker_l1(draft=True). dfly_state: the same ring for the DFly2 form with the drafter's state (fused/dfly2
    state.py DraftState: the keep's 1,600 B a core do not fit the RING_EXTRA ring; spec 3.4 R6 decision 1). The
    serving form (PrefillDecodeModel.open) opens the default ring and does not come here."""
    from models.experimental.hy4_preview.tt import prefill_bridge as pb

    return {
        "mesh_shape": MESH,
        "mesh_device": "BHGLX",  # (models/common/device_utils.py: 32 Blackhole chips; the tests here give the shape)
        "fabric_config": "FABRIC_2D_TORUS_XY",
        "reliability_mode": "RELAXED_INIT",
        "fabric_tensix_config": "DISABLED",
        "fabric_udm_mode": "DISABLED",
        "fabric_manager": "DEFAULT",
        "fabric_max_packet_payload_size_bytes": pb.fabric_payload_size(),  # (12,352: the sender's ops are sized by it)
        "l1_small_size": pb.SHARED_L1_SMALL,  # 32,768
        "trace_region_size": TRACE_REGION,  # (with trace=True; a step's trace is far smaller)
        "worker_l1_size": ring_worker_l1(draft or dfly_state),
        "dispatch_core_type": "WORKER",
        "dispatch_core_axis": "COL",
    }


def require_mtp(ck, what: str) -> None:
    """Refuse the MTP draft form (``what``: the argument that asks for it) on a checkpoint without an MTP layer
    (tencent/Hy4: num_nextn_predict_layers 0; spec hy4_backbone_decode_spec.md 2 row 3, 3.3). Without the refusal
    the build dies later on a KeyError of model.mtp_layers.0.*, or reads nothing and drafts from garbage."""
    if "mtp" not in ck.forms:
        from models.experimental.hy4_preview.checkpoint import CheckpointError

        raise CheckpointError(f"{what}: {ck.name} has no MTP layer (its forms: {', '.join(ck.forms)}; {ck.root})")


def resolve_latent_eps(latent_eps, ck) -> tuple:
    """(the latent norms' eps a model runs at, whether it is FOREIGN): ``latent_eps`` None is the checkpoint's
    (``ck.latent_eps``: the preview 1e-6, tencent/Hy4 1e-5); a value given that differs from it is foreign: allowed
    on a bare DecodeModel (the eps-site tests), never in a serving class (PrefillDecodeModel, BoardEngine)."""
    own = float(ck.latent_eps)
    eps = own if latent_eps is None else float(latent_eps)
    return eps, eps != own


def zero_fill(tensor):
    """Zeros in every page of a DRAM tensor, written by the chips (models/demos/deepseek_v3_b1 DRAMZeroFill: what
    the prefill stack zeroes its caches with). On the mock the program is compiled and not run."""
    from models.demos.deepseek_v3_b1.micro_ops.dram_zero_fill.op import DRAMZeroFill

    if not is_mock():
        return DRAMZeroFill.op(tensor)
    run = ttnn.generic_op
    ttnn.generic_op = ttnn.experimental.prepare_generic_op
    try:
        DRAMZeroFill.op(tensor)
    finally:
        ttnn.generic_op = run


class DecodeModel:
    rows: int = ROWS  # rows per pass
    max_positions: int  # tokens one row can hold
    supports_logits: bool = False  # (an instance built with keep_logits=True: step(.., want_logits=True))
    # reset_row(row, keep=k): the row goes back to position k. By the storage's rule (a row reads only positions
    # below its next one; the scan masks by the context length; every full layer's cut rewrites the selection table
    # before any P2 of the step reads it) nothing has to be undone. Shown on the board at 6 layers (tests/
    # test_decode_model.py test_rewind, log mf_dm_L6_rw_tr: the continuation after a rewind equals a fresh feed in
    # every bit of the logits; PLAN.md sections 58, 59).
    supports_rewind: bool = True

    def __init__(
        self,
        mesh_device,
        layers=78,
        max_positions=65_536,
        trace=False,
        keep_logits=False,
        fidelity="recommended",
        moe_fidelity="p02",
        wait_limit=30_000_000,
        append="nearest",
        zero=True,
        check_every=64,
        slow_pass_s=1.0,
        mlp_split="tp32",
        latent_scale=None,
        stores=None,
        expert_order="present",
        shared_streams=None,
        tables=False,
        mtp=False,
        mtp_streams=None,
        feed=None,
        shard_tables=False,
        walk=None,
        dfly=False,
        latent_eps=None,
        drafter=None,
    ):
        """layers: the checkpoint's first ``layers`` layers with the model's head (78: the model; fewer: the cut
        models the reference's goldens are recorded for). max_positions: rounded up to frames of 8,192.
        trace: the step's programs as ONE trace (the device must be opened with a trace region):
        the first step runs program by program (it compiles), at the second the programs are captured and the step
        is the capture's first replay, every later step is a replay.
        keep_logits: HEAD also writes the step's logits to a DRAM tensor (read_logits; step(want_logits=True)).
        check_every, slow_pass_s: ``status()`` is read, and a status that is not at rest raises out of the pass,
        after every pass that took longer than slow_pass_s on the host and after every check_every-th pass (0:
        only the slow ones). A bounded wait that ran out leaves a status and wrong data and takes seconds (its
        bound is 30,000,000 polls); one status() read costs 0.42 s on the host (32 chips' words, measured:
        mf_dm_L6_rw_tr), so it is not read after every pass. A stuck program raises by the operation timeout.
        The same in every form of the pass (_check_pass): the host-written inputs, ``feed``, and ``walk`` (there
        behind the pass's one read and before the next pass is queued ahead: the device is at rest).
        mlp_split: the MoE layers' expert layout (Stack(mlp_split=)): "tp32", or "tp8g4" (a mesh column owns 64
        routed experts, 1/8 of each on each of its 8 chips); the prepared streams of that split must be on disk
        (fused/model/convert.py --split). Layer 0's dense FFN is tp32 either way.
        stores: (latent rows, index keys), two device tensors in this model's layout that someone else allocated and
        filled (the prefill stack's caches for 8 users of max_positions positions); nothing is zeroed. Rows are
        taken over with adopt_row.
        latent_scale: AttnLayer(latent_scale=): the scalar for rows a truncating pack wrote; only with
        append="truncate" (the rows this model appends are then cut the same way).
        expert_order: "present", or "shared": every MoE layer's gate | up AND down streams in the order the prefill
        stack's expert views read (fused/moe/prepare.py format 2; the kernels under HY4_GATE_UP_SHARED and
        HY4_DOWN_SHARED, fused/moe/shared.py DEFINES; split tp8g4), from the files under HY4_SHARED_STREAMS.
        shared_streams: {layer: (gate | up tensor, down tensor)} of layers whose tensors someone else loaded (the
        one copy the prefill stack reads too, moe/shared.py SharedLayers): taken as they are, never freed here; the
        other MoE layers' tensors are loaded here (moe/shared.py own_stream).
        tables: the stores are read and written through frame tables (the module docstring; set_tables, bind_row).
        With stores=: the latent store [slots x layers, 1, cap x 256, 656] for any slots and cap, the key store
        [8 x full layers, 1, max_positions / 32, 128].
        mtp: the checkpoint's MTP layer beside the backbone, as one more layer of the same Stack ("The draft pass"
        below; needs tables=True). The latent store then has layers + 1 layer slots (the layer's cache is slot
        ``layers``; a store handed in must have them). Off: this model as it was, program for program.
        mtp_streams: where the MTP layer's expert streams are (fused/mtp/weights.py; default $HY4_MTP_STREAMS; with
        expert_order="shared" its shared-order files: default $HY4_MTP_SHARED_STREAMS).
        feed: the pass's per-row inputs are made on the device (ends_fused.py StepInputs / StepFeed,
        kernels/step_in.cpp in the IN program): the rows' positions, contexts and RoPE tiles from a step page each
        chip keeps and advances itself, the ids from the HEAD's ``ids_out`` of the pass before unless the host
        forces a row. The host then writes the page only when a row's position is not what the chips hold and the
        forced ids only for rows whose token is not the device's own: a free-running pass makes no host write.
        False: the host writes ids, positions, RoPE tiles and contexts before every pass (the form before).
        None (the default): True, unless the environment says HY4_DM_FEED=0 (a like-for-like run of the host form
        through a caller that does not pass the argument).
        shard_tables: the embedding table, and the draft form's token table (fused/mtp block_input.py), held ONCE on
        the mesh, sharded by token id (ends_fused.py EndsIn(sharded=True): chip c the rows of its 1/32 of the
        vocabulary; the pass's rows reach the root through the MLP transport): 1.438 GB of DRAM a chip back a table
        for + 36 us a launch of IN. False: the environment's HY4_IN_SHARDED decides (EndsIn's own default).
        walk: the ACCEPTANCE WALK ON THE DEVICE ("The walk on the device" below; fused/model/walk.py): the root does
        the walk of a pass of verify blocks in the next pass's IN program, so that ``decode_blocks_walk`` can queue
        the next pass right behind a pass's read, with no host write. Needs feed, HY4_DM_PACK=1 and the sharded
        tables. None (the default): the environment's HY4_DM_WALK=1. Off: no kernel text, no program, no page and no
        path of this model differs (every use is under ``if self.walk``).
        dfly: THE DFLY2 BACKBONE FORM (tencent/Hy4; spec hy4_specs/dfly2_device_spec.md 2.1, 3.6; "The DFly2 form"
        below): no MTP layer (78 latent slots, as without mtp), verify blocks of up to plan.MAX_WIDTH = 7 rows
        (``decode_blocks`` with no draft tail), the walk in the DFly2 form (walk.py dfly_walk / DflyWalkDriver,
        kernels/embed_hub.cpp HY4_IN_WALK == 2: DRAFT rows, the source page, the draft page), and the M-RoPE delta
        word in the step pages (StepInputs(delta=True); 0 for every row unless set_rope_deltas). Needs tables=True;
        not with mtp. Off: the model as before.
        latent_eps: the eps of the two latent norms (q_a_layernorm, kv_a_layernorm; fused/layer_attn
        AttnLayer(latent_eps=)). None: the checkpoint's (checkpoint.py checkpoint(): the preview's 1e-6, tencent/Hy4's
        1e-5; spec hy4_backbone_decode_spec.md 3.3). Another value is FOREIGN: built (the eps-site tests), logged as
        a warning and marked ``stamp["latent_eps_foreign"] = True``; the serving classes refuse it. Recorded in
        ``stamp``, which also names the checkpoint (``stamp["model"]``: checkpoint().stamp()). The model always
        hands its resolved eps and the checkpoint's index-key eps to the attention layers (AttnLayer(latent_eps=,
        key_eps=)); at 1e-6 the kernels have no HY4P_NORM_EPS define, as before.
        mtp=True: refused on a checkpoint without an MTP layer (tencent/Hy4), before anything is built.
        drafter: the DFly2 DRAFT SECTION (fused/dfly2 section.py Drafter; spec 3.4, WP5; dfly=True only): its draft
        layers are LayerStates of the Stack behind the backbone's (the verify pass's programs are the backbone's
        alone), their sites behind the head's, Z behind them; ``drafter.arm(x, src, start)`` makes the next pass run
        the section in front of its verify (host-fed x and BLOCK page: WP5; feed=False, so that the section's rows
        run at the pass's own positions). ``stamp["latent_eps"]`` is then {"backbone", "draft"} (spec R5). None:
        the model as before, program for program."""
        assert (
            rope_pairing() == "interleaved"
        ), "this checkpoint's RoPE pairing is interleaved: HY4_ROPE_PAIRING=interleaved"
        assert append in ("nearest", "truncate")
        from models.experimental.hy4_preview.checkpoint import checkpoint

        # the model's identity first, before anything touches the mesh: the checkpoint the weights are read from
        # ($HY4_HF_MODEL) decides the MTP layer and the eps (a process without one raises, naming the variable)
        self.checkpoint = ck = checkpoint()
        if mtp:
            require_mtp(ck, "DecodeModel(mtp=True)")
        t0 = time.perf_counter()
        self.mesh, self.layers, self.traced = mesh_device, int(layers), bool(trace)
        self.supports_logits, self.check_every, self._opened = bool(keep_logits), int(check_every), False
        self.slow_pass_s = float(slow_pass_s)
        self.mlp_split = mlp_split
        assert expert_order in ("present", "shared")
        assert expert_order == "present" or mlp_split == "tp8g4", "the shared expert order is the 8-chip-group layout's"
        assert not shared_streams or expert_order == "shared"
        self.expert_order, self.shared_streams = expert_order, dict(shared_streams or {})
        self.full = [n for n in range(self.layers) if PP.is_full(n)]
        self.frames = -(-int(max_positions) // kv_frames.FRAME_TOKENS)
        assert 1 <= self.frames <= kv_frames.TABLE_FRAMES
        self.max_positions = self.frames * kv_frames.FRAME_TOKENS
        self.acfg = AttentionConfig()
        self.tables = bool(tables)
        self.mtp = bool(mtp)
        assert not self.mtp or self.tables, "DecodeModel(mtp=True) reads and writes through frame tables: tables=True"
        self.dfly = bool(dfly)
        assert not self.dfly or (self.tables and not self.mtp), "DecodeModel(dfly=True): tables=True, no MTP layer"
        self.latent_eps, self.latent_eps_foreign = resolve_latent_eps(latent_eps, ck)
        if self.latent_eps_foreign:
            logger.warning(
                f"HY4_MF DecodeModel: latent eps {self.latent_eps} is FOREIGN to {ck.name} (whose latent norms run at "
                f"{ck.latent_eps}): a bare model for a test; marked in its stamp, refused by the serving classes"
            )
        self.drafter = drafter
        assert drafter is None or self.dfly, "a draft section: DecodeModel(dfly=True)"
        self.mtp_streams = mtp_streams
        self.cache_layers = self.layers + int(self.mtp)  # layer slots of the latent store
        # what this model is, as plain values (spec 4.5: the form, the RoPE pairing, the latent norms' eps, the
        # latent slots; the checkpoint: hy4_backbone_decode_spec.md 3.3); logged at the build. The weight files keep
        # their own stamps (moe/prepare.py container_stamp).
        self.stamp = {
            "form": "dfly2" if self.dfly else "mtp" if self.mtp else "plain",
            "rope_pairing": rope_pairing(),
            "latent_eps": self.latent_eps,
            "latent_slots": self.cache_layers,
            "model": ck.stamp(),
            # the scalar folded in for rows a truncating pack wrote (None: none, e.g. a model that appends nearest)
            "latent_scale": None if latent_scale is None else float(latent_scale),
        }
        if self.latent_eps_foreign:
            self.stamp["latent_eps_foreign"] = True
        if drafter is not None:  # (spec 3.4 R5: the eps a layer group)
            self.stamp["latent_eps"] = {"backbone": self.latent_eps, "draft": float(drafter.latent_eps)}
        self.st = st = Stack(
            mesh_device,
            fidelity=fidelity,
            moe_fidelity=moe_fidelity,
            wait_limit=wait_limit,
            attn_kwargs=dict(
                append=append,
                **({} if latent_scale is None else {"latent_scale": float(latent_scale)}),
                **({"reader_frames": True} if self.tables else {}),
                # (always the resolved values: the layer's own default would follow the checkpoint too, but a model
                # with a foreign eps must hand it down; at 1e-6 the kernels carry no define, as before)
                latent_eps=self.latent_eps,
                key_eps=float(ck.index_key_eps),
            ),
            mlp_split=mlp_split,
            moe_defines=self._shared_defines() if expert_order == "shared" else (),
        )
        # the two stores (allocated here, zeroed after every L1 tensor of the step exists)
        lat = kv_frames.Kind(
            "latent",
            self.cache_layers,
            kv_frames.LATENT.width,
            kv_frames.LATENT.shard_bytes,
            kv_frames.LATENT.row_stride,
        )
        idx = kv_frames.Kind("index", len(self.full), kv_frames.INDEX.width, kv_frames.INDEX.shard_bytes, 0)
        self.own_stores = stores is None
        if self.own_stores:
            self.kv = kv_device.allocate(mesh_device, kv_frames.Geometry.contiguous(lat, self.frames), ROWS)
            self.keys = kv_device.allocate(mesh_device, kv_frames.Geometry.contiguous(idx, self.frames), ROWS)
        else:
            self.kv, self.keys = stores
        # the two stores as pools of frames (without tables: 8 slots of max_positions each, read by the slot)
        self.lat_store = kv_frames.Store.of(lat, tuple(self.kv.shape))
        self.key_store = kv_frames.Store.of(idx, tuple(self.keys.shape))
        # (a key store handed in with cap == 1 is a frame-major pool; with slots < ROWS it is K slots of
        # max_positions: both are read and appended through tables only)
        paged_keys = self.key_store.slots != ROWS or self.key_store.cap != self.frames
        self.key_slots = self.key_store.slots if paged_keys else None
        assert not paged_keys or (self.tables and not self.own_stores and self.key_store.frames >= ROWS), (
            f"the index-key store is {tuple(self.keys.shape)}: paged key pool only with tables=True, handed "
            f"in, and with at least {ROWS} frames"
        )
        assert self.key_store.cap == 1 or (self.key_store.slots <= ROWS and self.key_store.cap == self.frames), (
            f"the index-key store is {tuple(self.keys.shape)}; expected frame-major (cap=1) or <= {ROWS} slots "
            f"of {self.max_positions} positions over {idx.layers} full layers"
        )
        assert self.tables or (self.lat_store.slots, self.lat_store.cap) == (ROWS, self.frames), (
            f"the latent store is {tuple(self.kv.shape)}; without tables it is {ROWS} slots of {self.max_positions} "
            f"positions over {lat.layers} layers: {kv_frames.Store(lat, ROWS, self.frames).tensor_shape()}"
        )
        for tensor, store in ((self.kv, self.lat_store), (self.keys, self.key_store)):
            kv_device.check_layout(tensor, store.geometry, store.slots)
            store.base(store.frames - 1)  # (asserts that the last frame's base fits a table entry)
        self.pool_frames = min(self.lat_store.frames, self.key_store.frames)
        if self.tables:
            from models.experimental.hy4_preview.fused.indexer_scan import indexer_scan as isc

            # (Scan takes its keys through frame tables when its module's FRAMES_DEFAULT is set: the scan's own switch
            # for "every Scan through tables", HY4_SCAN_FRAMES=1 at import; set here for the one Scan set_indexer makes)
            was, isc.FRAMES_DEFAULT = isc.FRAMES_DEFAULT, True
            try:
                st.set_indexer(
                    self.keys,
                    len(self.full),
                    stripe_rows=self.frames * kv_frames.FRAME_ROWS,
                    **({} if self.key_slots is None else {"key_slots": self.key_slots}),
                )
            finally:
                isc.FRAMES_DEFAULT = was
            assert st.scan.frame_tables is not None and st.scan.geometry == self.key_store.geometry
        else:
            st.set_indexer(self.keys, len(self.full))
        self._load()
        self.cfg = SL.SparseMlaConfig(
            rows_per_slot=self.lat_store.cap * kv_frames.FRAME_ROWS, num_layers=self.cache_layers
        )
        st.set_cache(self.cfg, self.kv)
        if self.drafter is not None:  # (the drop counter's DRAM page, made in Drafter.build: spec 3.5, R1)
            self.drafter.attach_cache(st)
        self._bound = None
        if self.tables:
            assert st.a.sm.frame_tables is not None and st.a.sm.geometry == self.lat_store.geometry
            assert st.a.append_geometry() == self.lat_store.geometry
            assert st.af.key_geometry == self.key_store.geometry and st.af.frames is st.a.frames
            # what the pieces wrote at their start (identity tables of a slot-major store), as the binding: row r on
            # the frames of slot r of each store (the same pool frames in both only for a store of 8 slots of max_positions)
            self._bound = [None] * ROWS
        # the ends: the embedding table, the LM head's streams
        table, head_w = PP.checkpoint_tensors(["model.embed_tokens.weight", "lm_head.weight"])
        self.vocab = int(table.shape[0])
        assert self.vocab == EF.VOCAB_PER_CHIP * mesh_device.get_num_devices(), self.vocab
        self.ein = EF.EndsIn(st, table, sharded=True if shard_tables else None)
        self.shard_tables = bool(self.ein.sharded)
        stream = EF.head_stream(mesh_device, lambda c: head_w[c * EF.VOCAB_PER_CHIP : (c + 1) * EF.VOCAB_PER_CHIP])
        # HY4_TAIL_HEADS=1 (off by default; with the site chain and the MLP program's resident site): the HEAD's and
        # the draft head's sites read their entries from the chain's range, where the MLP program before them has
        # brought them anyway, instead of fetching them again (15 us of each head, and a 29 KB binary that is not
        # one of the launch ring's equal entries); the layer in front of a head (the last backbone layer, the MTP
        # layer) runs its MLP program's site without the tail (LayerState.head_next). Bit-equal to off.
        self.heads_resident = (
            os.environ.get("HY4_TAIL_HEADS") == "1"
            and bool(getattr(st.a, "site_chain", False))
            and bool(getattr(st, "mlp_site_resident", False))
        )
        if self.heads_resident:
            st.layers[self.layers - 1].head_next = True
        # HY4_TAIL_P1=1 (with HY4_TAIL_HEADS=1 and the draft pass; off by default): the MTP layer's P1 reads its site's
        # entry from the chain's range too (resident, unsplit: bit-equal): the HEAD before the fill and the draft
        # head before every step bring it there when their own site is done (EndsHead(relay_next=)); the block
        # input's four programs between leave that range on the site cores alone.
        self.mtp_p1_resident = self.heads_resident and bool(mtp) and os.environ.get("HY4_TAIL_P1") == "1"
        relay_next = self.mtp_sites()["attn"] if self.mtp_p1_resident else None
        self.head = EF.EndsHead(st, 2 * self.layers, stream, K=1, resident=self.heads_resident, relay_next=relay_next)
        self.ids_in, self.ids_out = EF.id_tensor(mesh_device), EF.id_tensor(mesh_device)
        # feed=True: the step pages, the RoPE table (128 B a position, DRAM) and the host's side of them
        self.sin = self.feed = None
        if feed is None:
            feed = os.environ.get("HY4_DM_FEED", "1") != "0"
        # HY4_DM_PACK=1 (feed=True): ONE host write and ONE host read a pass (ends_fused.py Pack): the pass's step
        # page, the draft steps' pages and the two forced-id pages are slots 0, 1, 2, 3, 4 of one tensor of 192-byte
        # pages (wpack; _flush_pack writes it before a pass is queued); the ids the HEAD, the draft head and the
        # draft steps' heads write are slots 0, 1, 2, 3 of one tensor of 64-byte pages (rpack; the pass's id read
        # brings all of them). No kernel is changed. Off by default.
        self.wpack = self.rpack = None
        self._pack_read = (None, -1)  # (rpack as the pass's id read found it, the step it belongs to)
        if walk is None:
            # (the environment's switch is for the form the engine serves: a model asked for with feed=False, the
            # host-written inputs of the form before, has no walk)
            walk = os.environ.get("HY4_DM_WALK", "0") == "1" and bool(feed)
        self.walk = bool(walk)
        if self.walk:
            assert feed and os.environ.get("HY4_DM_PACK", "0") == "1" and self.shard_tables, (
                "HY4_DM_WALK=1: the walk on the device needs the pass's inputs on the device (feed), the packs "
                "(HY4_DM_PACK=1) and the sharded tables (shard_tables=True / HY4_IN_SHARDED=1)"
            )
        if feed and os.environ.get("HY4_DM_PACK", "0") == "1":
            # (walk: a sixth host-written slot, the walk page; a fifth read slot, what the pass fed. The DFly2 form's
            # walk: write slots 1 and 2 are the draft page and the host's source page (no draft steps' pages), the
            # read pack is HEAD's ids | what the pass fed | the rows' sources)
            self.wpack = EF.Pack(mesh_device, slots=6 if self.walk else 5, page_words=EF.PAGE_WORDS)
            reads = (3 if self.dfly else 5) if self.walk else 4
            self.rpack = EF.Pack(mesh_device, slots=reads, page_words=EF.ID_WORDS)
            self.ids_out = self.rpack.view(0)
        if feed:
            page = None if self.wpack is None else self.wpack.view(0)
            self.sin = EF.StepInputs.of_stack(st, self.max_positions, page=page, delta=self.dfly)
            self.feed = EF.StepFeed(
                self.ein, self.sin, self.ids_out, root_chip=st.topo.chip(st.topo.root),
                force=None if self.wpack is None else self.wpack.view(3),
            )  # fmt: skip
        self._advance = None  # set_advance: what each row's position advances by after a pass (None: 1)
        self._foreign = False  # the pass's trace was handed out: someone may have replayed it (trace_id)
        self._pass = None  # the last pass's (tokens, positions): time_pass
        self._force_left = False  # the forced ids of the pass before were not cleared behind it (_inputs)
        # walk=True: the driver of passes queued ahead (walk.py WalkDriver on this model's walk_* methods); the walk
        # page and the forced page as the pack's next flush writes them; what decode_blocks_walk hands to _inputs
        # (the driver's pages of a host-written pass, the layout's rows: None for a plain pass); the tail's level
        self.wd = None
        self._walk_page, self._walk_forced = None, None
        self._walk_image = self._walk_rows = None
        self._walk_level, self._walk_sticky = 2, False
        self.last_read_t = None  # perf_counter() when the last pass's ids were on the host
        if self.walk:
            from models.experimental.hy4_preview.fused.model import walk as W

            self.wd = (W.DflyWalkDriver if self.dfly else W.WalkDriver)(self, log=logger.error)
            if os.environ.get(
                "HY4_WALK_FAULT"
            ):  # (a test: "last:40" / "below:1": WalkDriver.fault at that host-written pass)
                kind, _, n = os.environ["HY4_WALK_FAULT"].partition(":")
                assert kind in ("last", "below", "stop"), kind
                self.wd.fault_at = (kind, int(n or 1))
                logger.warning(f"HY4_WALK a FAULT is ordered (HY4_WALK_FAULT): {self.wd.fault_at}")
            self._walk_page, self._walk_forced = [0] * 8 + [W.IDLE] * 8 + [0] * 16, [0] * 16
            self.wpack.content[3] = lambda: self._walk_forced  # (the forced page: the host's rows of the next pass)
            self.wpack.content[5] = lambda: self._walk_page
            if self.dfly:  # (the draft page: host-written until the drafter's steps write it, WP7; the host's sources)
                self._draft_page, self._walk_source = [0] * 16, [W.NONE] * 16
                self.wpack.content[1] = lambda: self._draft_page
                self.wpack.content[2] = lambda: self._walk_source
                self._dfly_pass = None  # the last pass as the host knows it: (tokens, positions, kinds, src)
                self._ran_fed = None  # the read pack's fed page of the last pass read (walk_collect), for time_pass
        # The host's wait for a pass (feed=True). False: the blocking read of the ids is the wait (ttnn.from_device
        # holds the interpreter lock for as long as it blocks: no other Python thread runs during the pass). True: a
        # synchronize first (it releases the lock while it waits), then the reads find the device at rest: for a
        # process whose other threads have work of their own (a server's HTTP side). Set at any time.
        self.sync_before_read = False
        # The host kept busy for most of the wait (serve/spin_wait.py SpinWait: target(live rows) -> seconds to spin
        # before the blocking read, note(live rows, the whole wait)); None: the thread sleeps in the read.
        self.spin = None
        self.last_wait_s = None  # the last pass: seconds from the pass queued to its ids on the host
        self._root_tensors = {}  # id tensor -> the root chip's device tensor (kept: 32 objects are not made a read)
        self.kept = EF.logits_tensor(mesh_device) if keep_logits else None
        # the draft pass (mtp=True): the MTP layer's LayerState, its selection table and its head
        self.mtp_state = self.draft_sel = self.draft_head = self.draft_ids = None
        self.draft_programs = self.draft_trace = self.draft_block = None
        self.draft_passes = 0
        self.draft_steps = []  # set_draft_input(steps=): per draft step its tensors and programs
        self.draft_ranges, self.draft_starts_page = False, None  # set_draft_input(ranges=): the starts page
        self.draft_chain, self.draft_idle = "last", None  # set_draft_input(chain=)
        # set_draft_input(split=): the draft tail as traces of its own behind the pass's (the fill; the draft steps),
        # so that a pass runs only as much of it as its blocks want (set_draft_level): _tail_traces {"fill": id,
        # "steps": id}; _tail_level: what the next pass runs (1: the fill, 2: and the steps); _tail_ran: the last pass's
        self.tail_split, self._tail_traces, self._tail_level, self._tail_ran = False, None, 2, 2
        # draft_start[r]: the first position of row r's conversation the MTP layer has an entry for (set_draft_starts,
        # or assigned by the caller: the next pass takes it); _starts_page: what the chips' starts page holds
        self.draft_start = [0] * ROWS
        self._starts_page, self.starts_writes = [0] * ROWS, 0
        self._step_rows = None
        self._step_live = []  # per draft step the rows that run it in the next pass (set_step_rows)
        # (seconds the host spent in each part of a host-fed draft pass: what has to move to the device)
        self.host_s = {"hidden read": 0.0, "streams": 0.0, "selection": 0.0, "draft pass and its ids": 0.0}
        if self.mtp:
            self.mtp_state = st.layers[self.layers]
            assert len(st.layers) == self.layers + 1 and not self.mtp_state.full
            self.mtp_state.head_next = self.heads_resident
            # HY4_DRAFT_HEAD_BFP8=1 (off by default): the DRAFT head streams a BFP8 copy of the LM head (25.1 MB a
            # chip beside the BF16 stream's 47.2; converted on the host: nearest, ties to even) instead of the BF16
            # stream: half the bytes of the stage that takes a draft head's time (the lists: the stream at the DRAM's
            # rate). Only drafts come from it: a draft is verified by the next pass's HEAD on the BF16 stream, so no
            # committed token can change; what can change is how many drafts are accepted (a host control: 4 of
            # 1,000 third drafts). The pass's own HEAD is untouched.
            self.draft_head_bfp8 = os.environ.get("HY4_DRAFT_HEAD_BFP8") == "1"
            draft_stream = stream
            if self.draft_head_bfp8:
                draft_stream = EF.head_stream(
                    mesh_device,
                    lambda c: head_w[c * EF.VOCAB_PER_CHIP : (c + 1) * EF.VOCAB_PER_CHIP],
                    dtype=ttnn.bfloat8_b,
                )
            self.draft_head = EF.EndsHead(
                st,
                self.mtp_sites()["head"],
                draft_stream,
                K=1,
                resident=self.heads_resident,
                relay_next=self.mtp_sites()["attn"] if self.mtp_p1_resident else None,
            )
            self.draft_ids = EF.id_tensor(mesh_device) if self.rpack is None else self.rpack.view(1)
        ttnn.synchronize_device(mesh_device)
        if zero and self.own_stores:
            zero_fill(self.kv)
            zero_fill(self.keys)
            ttnn.synchronize_device(mesh_device)
        self.root = st.topo.chip(st.topo.root)
        self.programs = None  # the layers' programs, built at the first step
        self._trace_id = None
        self._trace_section = False  # (the captured pass holds the DFly2 draft section: _launch's check)
        # WP8 (spec 3.4 R4; Drafter.per_pass with D-in): the pass as traces of its own, queued with no host write
        # between them: "section" (D-in with the walk, the draft layers, Z, A, B), "step" (one correction step,
        # replayed S times), "verify4" (the verify behind a section: IN in the feed form, the layers with the
        # snapshots, HEAD, the keep) or, for a pass whose blocks are all one row wide, "verify2" alone (IN in the
        # walk + feed form 2, the layers, HEAD, the keep). _r4_traces: form -> trace; _r4_ran: the forms a pass has
        # launched program by program (compiled: a form is captured only behind that)
        self._r4_traces, self._r4_ran = {}, set()
        # (a host write of the pack in front of a pass queued ahead: walk_queue; 0 when the drafts are the device's)
        self.ahead_writes = 0
        # (the steps a PLAIN pass runs in the form of R4: 0; the build's warm-up sets it to compile and capture the
        # section's forms with a plain pass: warm_section)
        self._warm_steps = 0
        # WP6 (the walk, a test's switch): a pass queued ahead WITHOUT a trace (decode_blocks_walk's device passes in
        # an untraced model: launched program by program, no host write between, as the traced replay)
        self.ahead_untraced = False
        # (a test's hook, the walk: after(name) behind every program of the walk's passes, host-written or queued
        # ahead, which then run program by program; None: as before)
        self.walk_probe = None
        self.steps = 0
        self.status_reads, self.status_s = 0, 0.0  # _check_pass: the status reads behind passes, their seconds
        self._next = [0] * ROWS
        self._last = None
        # the MLP half's live rows (MlpLayer.set_rows: bit r = row r decodes; an idle row then picks no experts): what
        # the device holds, None: not known (written again at the next pass). All rows at construction.
        self._rows_mask = (1 << ROWS) - 1
        logger.info(
            f"HY4_MF DecodeModel: {self.layers} layers ({len(self.full)} full-indexer: {self.full[:6]}{'...' if len(self.full) > 6 else ''}), "
            f"{self.max_positions} positions a row ({self.frames} frames), append {append}"
            f"{'' if latent_scale is None else f', latent_scale {latent_scale}'}, stores {'its own' if self.own_stores else 'handed in'}, experts {mlp_split}"
            f"{', the MTP layer as layer ' + str(self.layers) if self.mtp else ''}, built in {time.perf_counter() - t0:.0f} s; "
            f"L1 tensors {st.l1_bytes()} B per core; stamp {self.stamp}"
        )

    # ------------------------------------------------------------------------------------------ weights
    def _load(self):
        st, n_layers = self.st, self.layers
        prefix = "model.layers.{}."
        site = lambda n, name: tuple(
            PP.checkpoint_tensors(
                [f"model.layers.{n}.{name}.hc_pre.{part}" for part in ("hc_fn", "hc_base", "hc_scale")]
            )
        )
        gammas = PP.checkpoint_tensors(
            [
                prefix.format(n) + name
                for n in range(n_layers)
                for name in ("input_layernorm.weight", "post_attention_layernorm.weight")
            ]
        )
        sites = [s for n in range(n_layers) for s in (site(n, "hc_attn_layer"), site(n, "hc_mlp_layer"))]
        fn, base, scale, norm_w = PP.checkpoint_tensors(
            [
                "model.hc_head.hc_head_fn",
                "model.hc_head.hc_head_base",
                "model.hc_head.hc_head_scale",
                "model.norm.weight",
            ]
        )
        head, norms = EF.head_site(fn, base, scale), list(gammas) + [norm_w]
        if self.mtp:
            # behind the head's site (index 2 N, as without the layer): mtp_sites()
            from models.experimental.hy4_preview.fused.mtp import weights as MW

            mtp_norms = MW.norms()
            extra = [head, MW.residual_site(), MW.residual_site(), EF.head_site(*MW.head_site())]
            norms += [norm_w] + [
                mtp_norms[k] for k in ("input_layernorm", "post_attention_layernorm", "final_layernorm")
            ]
        elif self.drafter is not None:
            # behind the head's site (index 2 N, as without the section): fused/dfly2 section.py Drafter.site_indices
            self.drafter.bind(self)
            extra, extra_norms = self.drafter.sites(head, norm_w)
            norms += extra_norms
        else:
            extra = []
        st.set_sites(sites + [head] + extra, norms)  # (the head's site: index 2 N)
        t0 = time.perf_counter()
        for n in range(n_layers):
            attention, _, indexer = PP.checkpoint_layer(n)  # (indexer: None on a shared-indexer layer)
            assert (indexer is not None) == (n in self.full)
            lw = L.layer_weights(attention, None, indexer)
            sink = attention["learnable_sink_param"].float().flatten()
            dense = n == 0
            rw = rb = None
            if not dense:
                rw, rb = PP.checkpoint_tensors(
                    [prefix.format(n) + "mlp.gate.weight", prefix.format(n) + "mlp.gate.e_score_correction_bias"]
                )
            st.add_layer(
                n,
                lw,
                sink,
                2 * n,
                2 * n + 1,
                cache_layer=n,
                dense=dense,
                router_weight=rw,
                router_bias=rb,
                streams=None if dense or self.expert_order == "present" else self._shared_order_streams(n),
            )
            if n < 6 or n % 12 == 5 or n == n_layers - 1:
                logger.info(
                    f"HY4_MF DecodeModel: layer {n} loaded ({time.perf_counter() - t0:.0f} s), L1 tensors {st.l1_bytes()} B per core"
                )
        self._log_sources(n_layers)
        if self.mtp:
            self._load_mtp()
        if self.drafter is not None:
            self.drafter.build(self)

    def _log_sources(self, n_layers):
        """One line: where this build's weights were read from (the directories as resolved, not as configured)."""
        from models.experimental.hy4_preview.fused.moe import prepare as MP

        if self.expert_order == "present":
            experts = (
                f"every layer's streams (split {self.mlp_split}; layer 0: the dense FFN, tp32) from {MP.DEFAULT_OUT}"
            )
        else:
            from models.experimental.hy4_preview.fused.moe import shared as MS

            handed = sorted(n for n in self.shared_streams if 0 < n < n_layers)
            experts = (
                f"the dense FFN of layer 0 from {MP.DEFAULT_OUT}; the MoE layers in the shared order: {len(handed)} "
                f"handed in (the tensors the prefill stack reads too), {max(n_layers - 1, 0) - len(handed)} of this "
                f"model's own from {MS.ROOT}"
            )
        logger.info(
            f"HY4_MF DecodeModel: weight sources: the attention, indexer, router, norm and head weights of {n_layers} "
            f"layers converted from the checkpoint {os.environ.get('HY4_HF_MODEL')} at this build (no cache of converted "
            f"decode weights is read); experts: {experts}"
        )

    def mtp_sites(self) -> dict:
        """The site-table entries of the draft pass, behind the backbone's 2 N and its head's (2 N): 2 N + 1 is a
        second copy of the head's entry that nothing runs. It keeps the MTP layer's attention site EVEN and its MLP
        site ODD, the parity the site chain is built on (an MLP site's program leaves the NEXT entry's data in the
        arena; an attention site's leaves nothing): the MTP layer's MLP program then leaves the draft head's entry
        there exactly as layer N - 1's leaves the head's."""
        n = self.layers
        return {"attn": 2 * n + 2, "mlp": 2 * n + 3, "head": 2 * n + 4}

    def _load_mtp(self):
        """The MTP layer as LayerState N (fused/mtp/weights.py): the backbone's kind of layer without an indexer of
        its own in use (it reads the selection the pass names: draft_pass), its two iHC sites constants that make
        them plain residuals, its cache layer slot N of the latent store, its experts layer 78 of fused/moe's
        container."""
        import os

        from models.experimental.hy4_preview.fused.mtp import weights as MW

        sites = self.mtp_sites()
        attention, _, sink = MW.attention_weights()
        weight, bias = MW.router()
        if self.expert_order == "present":
            root = self.mtp_streams or os.environ.get(MW.STREAMS_ENV, MW.DEFAULT_STREAMS)
            streams = MW.load_experts(self.mesh, self.mlp_split, root)
        else:
            # expert_order="shared": a Stack with shared layers compiles EVERY MoE layer for the shared order, so the
            # MTP layer's own streams are its shared-order files (fused/moe prepare.py format 2 of layer 78:
            # fused/serve/agentx/prepare_mtp_shared.py; mtp_streams or $HY4_MTP_SHARED_STREAMS)
            from models.experimental.hy4_preview.fused.moe import shared as MS

            assert self.mlp_split == MS.SPLIT, (self.mlp_split, MS.SPLIT)
            root = self.mtp_streams or os.environ.get(MW.SHARED_STREAMS_ENV, MW.DEFAULT_SHARED_STREAMS)
            record = MW.model_record()  # the MTP layer's record, as the present order's load_experts asks for it
            streams = [MS.own_stream(self.mesh, MW.MTP_LAYER, kind, root=root, model=record) for kind in MS.KINDS]
        logger.info(
            f"HY4_MF DecodeModel: weight sources: the MTP layer's experts ({self.expert_order} order) from {root}; its "
            f"attention, router and norm weights converted from the checkpoint {os.environ.get('HY4_HF_MODEL')}"
        )
        self.st.add_layer(
            self.layers,
            L.layer_weights(attention, None, None),
            sink,
            sites["attn"],
            sites["mlp"],
            cache_layer=self.layers,
            dense=False,
            router_weight=weight,
            router_bias=bias,
            streams=streams,
        )

    @staticmethod
    def _shared_defines():
        from models.experimental.hy4_preview.fused.moe import shared as MS

        return [MS.DEFINES["gate_up"], MS.DEFINES["down"]]

    def _shared_order_streams(self, n):
        """[gate | up, down] of MoE layer n in the shared order: the tensors handed in (shared_streams: the one copy
        the prefill stack reads too) or this model's own, loaded from the same files."""
        from models.experimental.hy4_preview.fused.moe import shared as MS

        assert self.mlp_split == MS.SPLIT, (self.mlp_split, MS.SPLIT)
        handed = self.shared_streams.get(n)
        if handed is not None:
            gate_up, down = handed
            return [gate_up, down]
        return [MS.own_stream(self.mesh, n, kind) for kind in MS.KINDS]

    # ------------------------------------------------------------------------------------------ the interface
    def reset_row(self, row: int, keep: int = 0) -> None:
        """keep == 0: row ``row``'s conversation starts empty; its next position is 0. 0 < keep <= the row's next
        position: the row keeps positions [0, keep) and its next position is ``keep`` (a rewind). Nothing is written
        either way: positions below a row's next one are the only ones it reads, and its own steps append them (a
        step at position k overwrites the row's latent row and index key of position k in every layer before
        anything of that step reads them)."""
        assert 0 <= row < ROWS and 0 <= int(keep) <= self._next[row], (row, keep, self._next[row])
        self._next[row] = int(keep)

    def adopt_row(self, row: int, position: int) -> None:
        """Row ``row``'s slots hold positions [0, position) written by someone else (the prefill stack, into the
        stores this model was built on): its next position is ``position``. Nothing is written or checked: what the
        slots hold is the caller's word."""
        assert not self.own_stores, "adopt_row: a model built on stores=(the prefill stack's caches)"
        assert 0 <= row < ROWS and 0 <= int(position) < self.max_positions, (row, position, self.max_positions)
        self._next[row] = int(position)

    # ------------------------------------------------------------------------------------------ frame tables
    def table_tensors(self) -> list:
        """The four L1 tensors that hold the rows' frame tables: the row readers' and the latent append's (latent
        store), the key append's and the scan's (key store)."""
        assert self.tables, "DecodeModel(tables=True)"
        st = self.st
        return [st.a.sm.frame_tables.tensor, st.a.frames.tensor, st.af.key_frames.tensor, st.scan.frame_tables.tensor]

    def identity_frames(self, row: int) -> list:
        """The pool frames of slot ``row`` of a store of 8 slots of max_positions (the binding without tables)."""
        assert self.lat_store.cap == self.key_store.cap and self.lat_store.slots >= ROWS and self.key_slots is None
        return self.key_store.frames_of_slot(row)

    def set_tables(self, frame_ids) -> float:
        """Bind the rows: frame_ids[r] = the pool frames of row r's conversation in order (frame k holds its
        positions [8,192 k, 8,192 k + 8,192)), at most max_positions / 8,192 of them; None or [] = no conversation
        (the row must idle). Writes the four table tensors (a host write into L1 on every chip; the step's programs
        read them in place, traced or not). Rows may carry the SAME frame list: a group of rows on one conversation
        (a verify block: fused/mtp/plan.py; each row of a pass must then run another position of it). Otherwise a
        frame may be in one row's table only. Returns the seconds it took. The rows' positions are not touched:
        bind_row."""
        assert self.tables, "DecodeModel(tables=True)"
        assert len(frame_ids) == ROWS, len(frame_ids)
        t0 = time.perf_counter()
        ids = [[int(f) for f in (row or [])] for row in frame_ids]
        flat = [f for row in ids for f in row]
        owner = {}
        for row in ids:
            for f in row:
                assert (
                    owner.setdefault(f, row) == row
                ), "a frame is in the tables of two rows of different conversations"
            assert len(set(row)) == len(row), "a frame twice in a row's table"
        assert all(0 <= f < self.pool_frames for f in flat), (max(flat, default=0), self.pool_frames)
        assert all(len(row) <= self.frames for row in ids), ([len(row) for row in ids], self.frames)
        latent = [v for row in ids for v in self.lat_store.table(row)]
        keys = [v for row in ids for v in self.key_store.table(row)]
        st = self.st
        st.a.sm.frame_tables.write(latent)
        st.a.frames.write(latent)
        st.af.key_frames.write(keys)
        st.scan.frame_tables.write(keys)
        ttnn.synchronize_device(self.mesh)
        self._bound = ids
        return time.perf_counter() - t0

    def rewrite_tables(self) -> float:
        """The tables as set_tables last wrote them, written again (after something else wrote over this L1)."""
        assert self._bound is not None and all(b is not None for b in self._bound), "set_tables first"
        return self.set_tables(self._bound)

    def bind_row(self, row: int, position: int) -> None:
        """Row ``row``'s next position is ``position``: its table's frames hold positions [0, position) of its
        conversation (written by this model's steps on any row, or by someone else into the pool)."""
        assert self.tables, "DecodeModel(tables=True)"
        assert 0 <= row < ROWS and 0 <= int(position) < self.max_positions, (row, position, self.max_positions)
        self._next[row] = int(position)

    def step(self, tokens, positions, want_logits: bool = False):
        """One pass. tokens[r] None: row r is idle. An active row r runs token tokens[r] at position positions[r]
        (0 after reset_row, then one more each call), appends its latent row and index key in every layer, and gets
        the greedy next-token id back. Returns a list of 8: ids, None for idle rows; with want_logits (an instance
        built with keep_logits=True) the pair (that list, the pass's logits: a host fp32 tensor [8, vocab]; an idle
        row's are of no use). A pass that failed raises: a stuck program by the operation timeout, an id outside the
        vocabulary, a status that is not at rest (check_every, slow_pass_s: _check_pass)."""
        ids = self._step(tokens, positions)
        return (ids, self.read_logits()) if want_logits else ids

    @classmethod
    def open(cls, trace_region_size=TRACE_REGION, dfly_state=False, **kwargs) -> "DecodeModel":
        """Open the 8x4 mesh the way the tests' fixture does (mesh_requirements) and build the model on it; the mesh
        is then this object's to close (close()). trace defaults to True here (the mesh has its trace region).
        dfly_state: the model will carry the DFly2 drafter's state (fused/dfly2 state.py DraftState): the draft
        form's ring, as for mtp=True (spec 3.4 R6 decision 1)."""
        from models.experimental.hy4_preview.checkpoint import checkpoint
        from models.experimental.hy4_preview.tt import prefill_bridge as pb
        from tt_py_test_utils_common.device_params import get_updated_device_params

        assert not dfly_state or kwargs.get("dfly"), "dfly_state: a DecodeModel(dfly=True)"
        if kwargs.get("mtp"):  # (the constructor's refusal, made before the Galaxy's mesh is opened)
            require_mtp(checkpoint(), "DecodeModel(mtp=True)")
        # (the longer kernel config ring: mesh_requirements; a caller's own value in pb.device_params stays)
        params = dict(pb.device_params(), trace_region_size=int(trace_region_size))
        params.setdefault("worker_l1_size", ring_worker_l1(bool(kwargs.get("mtp")) or bool(dfly_state)))
        params = get_updated_device_params(params)
        fabric_config, reliability = params.pop("fabric_config"), params.pop("reliability_mode")
        router = params.pop("fabric_router_config")
        ttnn.set_fabric_config(
            fabric_config,
            reliability,
            None,
            ttnn.FabricTensixConfig.DISABLED,
            ttnn.FabricUDMMode.DISABLED,
            ttnn.FabricManagerMode.DEFAULT,
            router,
        )
        mesh = ttnn.open_mesh_device(mesh_shape=ttnn.MeshShape(*MESH), **params)
        try:
            model = cls(mesh, **dict({"trace": True}, **kwargs))
        except BaseException:
            ttnn.close_mesh_device(mesh)
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
            raise
        model._opened = True
        return model

    def close(self) -> None:
        """Release the trace; take the host-write registry off ttnn; close the mesh if open() opened it. Plain calls
        in the calling thread: call it from the thread that built the model, once, after the last pass."""
        from models.experimental.hy4_preview.fused.model import hostwrites

        try:
            self.release_trace()
        finally:
            hostwrites.uninstall()
            # (the windowed hub merges register themselves in a module list for tests/win_stats.py: this model's must
            # leave it, or the list keeps their L1 tensors alive and a second build in the same device session fails)
            from models.experimental.hy4_preview.fused.merges import topk_merge

            topk_merge.WIN_HUBS[:] = [h for h in topk_merge.WIN_HUBS if h.mesh_device is not self.mesh]
            if self._opened:
                self._opened = False
                for submesh in self.mesh.get_submeshes():
                    ttnn.close_mesh_device(submesh)
                ttnn.close_mesh_device(self.mesh)
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)

    # ------------------------------------------------------------------------------------------ the pass
    def _inputs(self, tokens, positions):
        assert len(tokens) == len(positions) == ROWS, (len(tokens), len(positions))
        active = [t is not None for t in tokens]
        for r in range(ROWS):
            if active[r]:
                p = int(positions[r])
                assert (
                    p == self._next[r]
                ), f"row {r}: position {p}, its next one is {self._next[r]} (reset_row starts a row at 0)"
                assert p < self.max_positions, f"row {r}: position {p} is beyond the {self.max_positions} a row holds"
                if self._bound is not None and self._bound[r] is not None:
                    # (an append to a frame the table does not map is skipped by the kernels: the row would lose it)
                    assert (
                        p < len(self._bound[r]) * kv_frames.FRAME_TOKENS
                    ), f"row {r}: position {p} is beyond the {len(self._bound[r])} frames its table maps"
                assert 0 <= int(tokens[r]) < self.vocab, f"row {r}: token id {tokens[r]}"
        pos = [int(positions[r]) if active[r] else None for r in range(ROWS)]
        st = self.st
        self._pass = ([int(tokens[r]) if active[r] else None for r in range(ROWS)], pos)
        if self.draft_block is not None and self.draft_ranges:
            self._sync_starts()
        if self.walk:
            self._walk_inputs(*self._pass)
        elif self.feed is not None:
            if self._foreign:  # (the chips' pages and ids are not known to be what the host's copies say)
                self.sin.held, self.feed.fed, self._foreign = None, [None] * ROWS, False
                if self.draft_steps:  # (their pages advanced with the replays too; nothing of theirs was of use)
                    rows, self._step_rows = self._step_rows, None
                    for step in self.draft_steps:
                        step["sin"].held = None
                    if self.draft_chain == "last":
                        self._write_step_rows(rows or {}, advance=self._advance)
            advance = self._advance or [1] * ROWS
            if advance != self.sin.steps:
                self.sin.write(pos, steps=advance)
                self.feed.writes["page"] += 1
            if self._force_left and not any(
                t is not None and self.feed.fed[r] != t for r, t in enumerate(self._pass[0])
            ):
                EF.write_ids(self.feed.force, [None] * ROWS)  # (forced ids of the pass before; this pass forces none)
                self.feed.writes["clear"] += 1
            self._force_left = False
            self.feed.inputs(*self._pass)
            if self._advance is not None and self.feed._forced:
                # rows in verify blocks (set_advance): every pass forces its rows' tokens again (no row of a block
                # takes the id the HEAD wrote for it), and a pass that forces any row writes all the forced words:
                # the clearing write behind the pass is left out
                self.feed._forced, self._force_left = False, True
        else:
            self.ein.write_ids(self.ids_in, [int(tokens[r]) if active[r] else 0 for r in range(ROWS)])
            st.set_positions([IDLE if p is None else p for p in pos])
            cos, sin = rope_cos_sin(torch.tensor([0 if p is None else p for p in pos]), self.acfg)
            st.set_rope(*frames.rope_tables(cos, sin))
            st.set_contexts([0 if p is None else p + 1 for p in pos])
        if self.draft_steps and self.draft_chain == "rows" and self._tail_level >= 2:
            # (every live row runs the steps, i positions on; a pass that does not run them leaves their pages alone)
            self._write_step_rows({r: p for r, p in enumerate(pos) if p is not None}, self._advance)
        if self.walk and self._walk_rows is not None:
            # (the device makes the rows of a block live by position itself: the mask is the LAYOUT's rows, written
            # with the pass that brings the layout; a row of it that idles by position picks on token 0 and appends
            # nothing, as every idle row did before the mask existed)
            rows, self._walk_rows = self._walk_rows, None
            self._set_live_rows([active[r] or r in rows for r in range(ROWS)])
            return active
        self._set_live_rows(active)
        return active

    def set_advance(self, advance=None) -> None:
        """feed=True: what each row's position advances by ON THE DEVICE after a pass (None: 1 for every row, plain
        decode). Rows of a verify block of n rows that expect all their drafts accepted take n: the next block of the
        same width then needs no write of the step page. The host's own count of a row's next position is not
        this: bind_row / the pass's positions say where a row runs, and a pass whose positions are not what the
        chips hold writes the page (one write of 192 B to every chip)."""
        self._advance = None if advance is None else [int(v) for v in advance]
        assert self._advance is None or len(self._advance) == ROWS

    @property
    def trace_id(self):
        """The pass's trace. With feed=True a replay of it from outside ``step`` is the NEXT pass on the device
        (positions advance, ids are the HEAD's): reading this marks the device-held inputs as unknown, and the
        model's next pass writes the step page and forces every live row's token. To time the pass: time_pass."""
        self._foreign = True
        return self._trace_id

    @trace_id.setter
    def trace_id(self, value):
        self._trace_id = value

    def time_pass(self, replays: int = 20, state: bool = True) -> float:
        """ms of the LAST pass on the device: its trace ``replays`` times back to back behind one synchronize, every
        replay the same rows, tokens and positions (feed=True: the step page written with an advance of 0 and the
        pass's tokens forced for the time of the replays; the next pass writes both again). R4 (WP8): the pass's
        traces (section, S steps, verify); state False: a pass of no section without the drafter's state (the
        snapshots' copies and the keep left out: spec 3.9's "8 x 1, the state off"; its trace captured here)."""
        if self._r4:
            assert self._pass is not None and self.traced and not is_mock(), "a traced model behind its passes"
            assert self._r4_ready(), f"the pass's traces are captured: {self._r4_forms()} / {sorted(self._r4_traces)}"
            if not state:
                assert self.drafter.steps == 0, "the state off: a pass of no section"
                if "verify2_nostate" not in self._r4_traces:
                    ttnn.synchronize_device(self.mesh)
                    with tracing.noted(self.mesh, "the decode step (R4): verify2_nostate"):
                        tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                        try:
                            self._r4_form("verify2_nostate")
                        finally:
                            ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                    self._r4_traces["verify2_nostate"] = tid
            return self._walk_time_pass(replays, level=2 if state else "nostate")
        assert state, "time_pass(state=False): the DFly2 pass in the form of R4"
        assert self._trace_id is not None and self._pass is not None, "a traced model after its third pass"
        if self.walk:
            return self._walk_time_pass(replays)
        if self.feed is not None:
            tokens, pos = self._pass
            keep = list(self.sin.steps)
            self.sin.write(pos, steps=[0] * ROWS)
            self.ein.write_ids(self.feed.force, tokens, forced=True)
            for step in (
                self.draft_steps if self._tail_ran >= 2 else ()
            ):  # (the steps' rows stay where the pass ran them)
                s = step["sin"]
                back = [p if p >= EF.IDLE_FROM else p - a for p, a in zip(s.held, s.steps)]
                s.write([None if p >= EF.IDLE_FROM else p for p in back], steps=[0] * ROWS)
            self._flush_pack()
        ttnn.synchronize_device(self.mesh)
        t0 = time.perf_counter()
        for _ in range(replays):
            self._replay(self._tail_ran)
        ttnn.synchronize_device(self.mesh)
        ms = 1e3 * (time.perf_counter() - t0) / replays
        if self.feed is not None:
            EF.write_ids(self.feed.force, [None] * ROWS)
            self.sin.steps, self.sin.passes = keep, self.sin.passes + replays
            self._foreign, self._force_left = True, False
        return ms

    def live_row_tensors(self) -> list:
        """The MLP halves' row-mask words that are device tensors of their own, and the attention half's live mask
        (AttnLayer(live=True)): what the host writes when the rows in use change (_set_live_rows)."""
        out = [self.st.a.live_mask] if getattr(self.st.a, "live", False) else []
        for m in self.st.mlps.values():
            rows = getattr(getattr(m, "op", None), "rows", None)
            if getattr(m, "row_mask", False) and isinstance(rows, ttnn.Tensor):
                out.append(rows)
        return out

    def _set_live_rows(self, active) -> None:
        """Tell the MLP half which rows decode in this pass (one host write to all chips, one word for every MoE
        layer), and the attention half when its X4 follows the rows in use (AttnLayer(live=True): one more word on
        every core), only when the set differs from what the device holds. The first step (it compiles) and the step that
        is captured run with all rows; the write is made here, with the pass's other inputs: after the pass before
        has completed (step synchronizes) and before this one is queued or captured."""
        mask = sum(1 << r for r in range(ROWS) if active[r])
        if self.steps < (2 if self.traced else 1):
            mask = (1 << ROWS) - 1
        if mask == self._rows_mask:
            return
        wrote = False
        for dense in (False, True):  # (the MoE layers' object; layer 0's dense FFN only if it has the mask)
            m = self.st.mlps.get(dense)
            if m is not None and getattr(m, "row_mask", False) and isinstance(getattr(m.op, "rows", None), ttnn.Tensor):
                m.set_rows(mask)
                wrote = True
        if getattr(self.st.a, "live", False):
            self.st.a.set_live(mask)
            wrote = True
        self._rows_mask = mask if wrote else (1 << ROWS) - 1

    def _replay(self, level: int = 2) -> None:
        """Queue the pass: its trace, and with a split tail the fill's and (level 2) the steps' behind it. R4: the
        pass's traces (they exist: _r4_ready)."""
        if self._r4:
            for form in self._r4_forms(level != "nostate"):
                ttnn.execute_trace(self.mesh, self._r4_traces[form], cq_id=0, blocking=False)
            return
        ttnn.execute_trace(self.mesh, self._trace_id, cq_id=0, blocking=False)
        if self._tail_traces is not None:
            ttnn.execute_trace(self.mesh, self._tail_traces["fill"], cq_id=0, blocking=False)
            if level >= 2:
                ttnn.execute_trace(self.mesh, self._tail_traces["steps"], cq_id=0, blocking=False)

    def _launch(self, after=None, tail=True):
        """IN, the layers' programs, HEAD, and (tail) the draft tail. after(name): called after each program has
        ended on every chip (the host may read between programs: an untraced step only)."""
        st, mesh = self.st, self.mesh
        if self.programs is None:
            if self.mtp or self.drafter is not None:  # (the Stack holds more layers: the verify pass is the backbone's)
                self.programs = [
                    (f"{name}[{state.key}]", io, desc)
                    for state in st.layers[: self.layers]
                    for name, io, desc in st.layer_programs(state, post=True)
                ]
            else:
                self.programs = st.step_programs(first_post=True, last_post=False)
        # (the DFly2 draft section in front of the verify: when the host armed it for this pass, Drafter.arm (WP5), or
        # in every pass while D-in is on (WP6: its first program walks, the verify's IN is then the feed form)
        section = self.drafter is not None and self.drafter.runs
        d_in = section and self.drafter.d_in is not None
        if section:
            if d_in:
                assert self.walk, "D-in: the walk's pages (DecodeModel(walk=True))"
                assert self._trace_id is None or self._trace_section, "a trace captured without the draft section"
            else:
                assert self.feed is None and not self.traced, "the draft section of WP5: host-written passes, no trace"
            self.drafter.launch(after)
        elif self.drafter is not None and self.drafter.d_in is not None:
            assert self._trace_id is None or not self._trace_section, "a trace captured with the draft section"
        # (WP6: the drafter's state behind every HEAD, R3: the keep's programs; none before D-in is attached)
        state = [] if self.drafter is None else self.drafter.keep_programs()
        if after is None:
            self._launch_in(feed_form=d_in)
            Stack.launch(self.programs)
            self.head.launch(self.ids_out, self.kept)
            Stack.launch(state)
            if self.draft_block is not None and tail:
                self._draft_tail()
            return
        self._launch_in(feed_form=d_in)
        ttnn.synchronize_device(mesh)
        after("in")
        for name, io, desc in self.programs:
            Stack.launch([(name, io, desc)])
            ttnn.synchronize_device(mesh)
            after(name)
        self.head.launch(self.ids_out, self.kept)
        ttnn.synchronize_device(mesh)
        after("head")
        for one in state:
            Stack.launch([one])
            ttnn.synchronize_device(mesh)
            after(one[0])
        if self.draft_block is not None:
            self._draft_tail()
            ttnn.synchronize_device(mesh)
            after("draft")

    # ---- WP8: the pass as traces (spec 3.4 R4) -------------------------------------------------------------------
    @property
    def _r4(self) -> bool:
        """The DFly2 pass in the form of R4: a drafter with D-in whose steps the host sets a pass (Drafter.per_pass)."""
        dr = self.drafter
        return dr is not None and dr.d_in is not None and dr.per_pass

    def set_pass_steps(self, steps: int) -> None:
        """WP8 (R4): the correction steps of the next pass, S = (the widest block of its layout) - 1 (0: no section,
        the verify alone). Called by the walk's driver (``walk_steps``) before it writes or queues a pass; a model
        without R4 takes no part (its section runs in every pass with its fixed steps)."""
        if self._r4:
            self.drafter.set_steps(steps)

    def walk_steps(self, steps: int) -> None:
        """DflyWalkDriver: S of the pass it is about to write or queue (set_pass_steps)."""
        self.set_pass_steps(steps)

    def warm_section(self, steps: int) -> None:
        """The build's warm-up in the form of R4 (PrefillDecodeModel): the PLAIN passes from here on run ``steps``
        correction steps (0: none, the default), so that a plain pass compiles and captures the section's traces
        too. Every row of a plain pass is a TOKEN row: the section runs on them and nothing reads its drafts."""
        assert 0 <= int(steps) <= ROWS - 1, steps
        self._warm_steps = int(steps)

    def _r4_forms(self, state: bool = True) -> list:
        """The traces of the next pass in queue order (R4): the section, S steps, the verify behind them; or the verify
        alone. state False: the verify without the drafter's state (time_pass(state=False): a pass of no section
        only, timing)."""
        steps = self.drafter.steps
        if steps:
            assert state, "the state is part of every pass with a section"
            return ["section"] + ["step"] * steps + ["verify4"]
        return ["verify2" if state else "verify2_nostate"]

    def _launch_verify(self, feed_form: bool, state: bool = True) -> None:
        """The verify of a pass: IN (the feed form 4 behind a section, else the walk's form), the backbone's layers,
        HEAD, the drafter's state (the keep) behind it. state False: the layers without the snapshots' copies and no
        keep (time_pass(state=False))."""
        progs = self.programs if state else [p for p in self.programs if not p[0].startswith("snap")]
        self._launch_in(feed_form=feed_form)
        Stack.launch(progs)
        self.head.launch(self.ids_out, self.kept)
        if state:
            Stack.launch(self.drafter.keep_programs())

    def _r4_form(self, form: str) -> None:
        """Launch the programs of one trace form (a capture records them)."""
        if form == "section":
            Stack.launch(self.drafter.section_programs())
        elif form == "step":
            Stack.launch(self.drafter.step_programs())
        else:
            self._launch_verify(feed_form=form == "verify4", state=form != "verify2_nostate")

    def _r4_ready(self, state: bool = True) -> bool:
        return all(f in self._r4_traces for f in self._r4_forms(state))

    def _r4_pass(self) -> None:
        """Queue the next pass of a traced model in the form of R4: its traces back to back (no host write between
        them). A form no pass has launched yet: the whole pass program by program (it compiles; a real pass); a form
        launched before and not captured: captured here (a capture records and runs nothing), then replayed."""
        forms = self._r4_forms()
        if not set(forms) <= self._r4_ran:
            self._launch()
            self._r4_ran.update(forms)
            return
        for form in dict.fromkeys(forms):
            if form not in self._r4_traces:
                with tracing.noted(self.mesh, f"the decode step (R4): {form}"):
                    tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                    try:
                        self._r4_form(form)
                    finally:
                        ttnn.end_trace_capture(self.mesh, tid, cq_id=0)
                self._r4_traces[form] = tid
        for form in forms:
            ttnn.execute_trace(self.mesh, self._r4_traces[form], cq_id=0, blocking=False)

    def _launch_in(self, feed_form=False):
        """The verify's IN. feed_form (WP6, a pass with D-in in front): embed_hub.cpp HY4_IN_WALK == 4, no walk and no
        step kernel (D-in walked and made the pass's positions)."""
        if self.walk:
            pages = {"page": self.wpack.view(5), "steps": [step["sin"].page for step in self.draft_steps]}
            if self.dfly:  # (the DFly2 form: the draft page and the host's sources; embed_hub.cpp HY4_IN_WALK == 2)
                pages.update(drafts=self.wpack.view(1), source=self.wpack.view(2))
            if feed_form:
                assert self.dfly
                self.ein.launch(self.ids_out, self.feed.force, step=None, walk=dict(pages, form=4))
                return
            self.ein.launch(self.ids_out, self.feed.force, step=self.sin, walk=pages)
        elif self.feed is not None:
            self.ein.launch(self.ids_out, self.feed.force, step=self.sin)
        else:
            self.ein.launch(self.ids_in)

    def _flush_pack(self) -> None:
        """HY4_DM_PACK: the pass's pages in one host write, if any of them changed (before anything that reads them
        is queued)."""
        if self.wpack is not None:
            wrote = self.wpack.flush()
            if self.walk and wrote and not self._walk_forced[8]:
                # (the root clears the forced page behind the pass that takes it: a later flush must not bring the
                # host's rows of this pass back)
                self._walk_forced = [0] * 16

    def _step(self, tokens, positions, after=None):
        active = self._inputs(tokens, positions)
        self._flush_pack()
        t0 = time.perf_counter()
        ran = 2  # (what of the draft tail this pass runs: everything, unless its traces are split)
        if after is not None or not self.traced or self.steps == 0 or is_mock():
            assert self._tail_level >= 2 or is_mock(), "a pass launched program by program runs the whole tail"
            self._launch(after)  # (the first step compiles every program)
            if self._r4:
                self._r4_ran.update(self._r4_forms())
        elif self._r4:  # (WP8: the pass as traces; compiled, captured or replayed by its forms)
            self._r4_pass()
        elif self._trace_id is None:
            # (a capture RECORDS the step's programs and runs none of them: on the board the ids, the logits and the
            # stores were those of the step before after it, log mf_dm_L6_P31_tr; this step is the first replay)
            split = self.tail_split and self.draft_block is not None
            # (tracing.noted: the host's allocator books around the capture, if a build asks for them)
            # (WP6: the trace holds the draft section or not, as the drafter is at the capture: _launch checks it)
            self._trace_section = self.drafter is not None and self.drafter.runs
            with tracing.noted(self.mesh, "the decode step"):
                self._trace_id = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                try:
                    self._launch(tail=not split)
                finally:
                    ttnn.end_trace_capture(self.mesh, self._trace_id, cq_id=0)
            if split:
                traces = {}
                for name, launch in (("fill", self._tail_fill), ("steps", self._tail_steps)):
                    with tracing.noted(self.mesh, f"the step's tail: {name}"):
                        traces[name] = ttnn.begin_trace_capture(self.mesh, cq_id=0)
                        try:
                            launch()
                        finally:
                            ttnn.end_trace_capture(self.mesh, traces[name], cq_id=0)
                self._tail_traces = traces
            ran = self._tail_level
            self._replay(ran)
        else:
            ran = self._tail_level
            self._replay(ran)
        self._tail_ran = ran
        if self.feed is not None:
            self.feed.queued()  # (clears the forced ids behind the pass; the host's copy of the pages advances)
            if self.draft_block is not None and ran >= 2:
                for step in self.draft_steps:
                    step["sin"].queued()
        self.steps += 1
        if is_mock():
            out = [0] * ROWS
        elif self.feed is not None:
            # (no synchronize by default: the read is a blocking read on the pass's command queue and returns
            # behind it; sync_before_read: the wait with the interpreter lock released)
            spin, live = self.spin, sum(active)
            if spin is not None:
                until = t0 + spin.target(live)
                while time.perf_counter() < until:
                    pass
            if self.sync_before_read:
                ttnn.synchronize_device(self.mesh)
            out = self.feed.read()
            self.last_wait_s = time.perf_counter() - t0  # (from the pass queued to its ids on the host)
            if self.rpack is not None:  # (the drafts' ids of this pass came with the same read)
                self._pack_read = (self.feed.last_read, self.steps)
            if spin is not None:
                spin.note(live, time.perf_counter() - t0)
            self._check_pass(out, active, self.last_wait_s, self.steps, probed=after is not None)
        else:
            ttnn.synchronize_device(self.mesh)
            out = EF.read_ids(self.ids_out, chip=self.root)
            self._check_pass(out, active, time.perf_counter() - t0, self.steps, probed=after is not None)
        for r in range(ROWS):
            if active[r]:
                self._next[r] += 1
        self._last = [out[r] if active[r] else None for r in range(ROWS)]
        return list(self._last)

    def _check_pass(self, ids, active, seconds: float, step: int, probed: bool = False) -> None:
        """Behind a pass's id read, in every form of the pass (host-written inputs, feed, the walk's passes), with
        the device at rest: an id outside the vocabulary on a row the pass ran raises; ``status()`` is read after a
        pass that took longer than slow_pass_s (``seconds``: from the pass queued to its ids on the host; a wait
        that ran out takes seconds) and after every check_every-th pass, and a status that is not at rest raises.
        probed: a pass launched program by program (the caller reads the device itself): no status read."""
        bad = [r for r in range(ROWS) if active[r] and not 0 <= int(ids[r]) < self.vocab]
        if bad:
            raise RuntimeError(
                f"DecodeModel: step {step}: rows {bad} got ids outside the vocabulary: {[ids[r] for r in bad]}"
            )
        slow = seconds > self.slow_pass_s
        if not probed and (slow or (self.check_every and step % self.check_every == 0)):
            t0 = time.perf_counter()
            status = self.status()
            self.status_reads, self.status_s = self.status_reads + 1, self.status_s + time.perf_counter() - t0
            if status:
                raise RuntimeError(
                    f"DecodeModel: step {step} left a status (a wait ran out; the pass's data are not valid): {str(status)[:600]}"
                )

    def step_probed(self, tokens, positions, after):
        """A step launched program by program with ``after(name)`` between programs (names: "in", "p1[n]",
        "scan[n]", "merge[n]", "cut[n]", "p2[n]", "mlp[n]", "head"): tests read the device between programs."""
        return self._step(tokens, positions, after=after)

    # ------------------------------------------------------------------------------------------ host views
    def next_position(self, row: int) -> int:
        return self._next[row]

    def read_logits(self) -> torch.Tensor:
        """[8, vocab] fp32: the last step's logits (keep_logits=True)."""
        assert self.kept is not None, "DecodeModel(keep_logits=True)"
        ttnn.synchronize_device(self.mesh)
        return EF.read_logits(self.kept).permute(1, 0, 2).reshape(ROWS, -1)

    def read_selection(self) -> list:
        """The selection table as the last cut left it: per row the sorted positions picked (int64)."""
        ttnn.synchronize_device(self.mesh)
        picked = [[] for _ in range(ROWS)]
        for d in range(self.mesh.get_num_devices()):
            counts, rows = self.st.cut.read(d)
            for u in range(ROWS):
                r = rows[u, : int(counts[u])]
                picked[u].append(
                    (r // kv_frames.STRIPE_BLOCK * kv_frames.CHIPS + d) * kv_frames.STRIPE_BLOCK
                    + r % kv_frames.STRIPE_BLOCK
                )
        return [torch.cat(p).sort().values for p in picked]

    def status(self) -> dict:
        """Everything that is not at rest after a step (empty when the step completed): both halves' words, the
        merge's time-out flag, the HEAD's canary."""
        out = dict(self.st.status())
        flags = self.st.merge.read()["flags"]
        if bool((flags & MERGE_TIMEOUT).any()):
            out[("merge", "timeout")] = sorted(set(flags.flatten().tolist()))
        canary = self.head.canary_summary()
        if canary["failed"]:
            out[("head", "canary")] = canary
        return out

    def release_trace(self):
        for trace in (self._tail_traces or {}).values():
            ttnn.release_trace(self.mesh, trace)
        self._tail_traces = None
        if self.draft_trace is not None:
            ttnn.release_trace(self.mesh, self.draft_trace)
            self.draft_trace = None
        if self._trace_id is not None:
            ttnn.release_trace(self.mesh, self._trace_id)
            self._trace_id = None
        for trace in self._r4_traces.values():
            ttnn.release_trace(self.mesh, trace)
        self._r4_traces = {}

    # ------------------------------------------------------------------------------------------ the draft pass
    # DecodeModel(mtp=True). A verify pass is ``step`` as it is; rows of a group run consecutive positions of one
    # conversation (set_tables with equal frame lists, bind_row). The draft pass runs the MTP layer over the SAME rows
    # at the SAME positions (the positions tensor and the RoPE tiles of the verify pass stay): P1 | P2 | MLP of
    # LayerState N and a second HEAD on its own site; a row's greedy id is its draft of the token two positions on.
    # Its input today comes from the host (draft_pass(x, ..): the block input computed from read_hidden()); its
    # selection is the table the backbone's last full-indexer layer left in the verify pass (every position up to
    # the row's own while the context fits the top-k), or a table the host writes (visible=).
    def set_draft_input(self, block, steps: int = 0, ranges: bool = True, chain=None, split=None) -> None:
        """The draft pass INSIDE the pass (no host between the verify and the draft): ``block`` (fused/mtp
        block_input.py DeviceBlockInput) computes the layer's block input on the device from the HEAD's ids and the
        hidden the HEAD broadcast; behind it the MTP layer's P1 (with the post-mix of that input), P2, MLP and the
        draft head run in the same launch sequence, hence in the same trace. Before the first step. ``step`` then
        returns the verify's ids as before and ``read_drafts`` the pass's drafts.

        steps (0 .. 2): DRAFT STEPS behind it in the same trace, the device's own draft ids fed back: step i is the
        same tail once more (the block input from the ids and the hub's x the draft head before it left, the layer,
        the draft head) with the STEP's rows one position further: its own positions, RoPE tiles and selection
        table, which the host writes before the pass (``set_step_rows``: which rows run the steps is known before
        the pass; every other row idles in them and appends nothing). ``read_draft_steps`` returns their ids.

        ranges (the default): the MTP layer's P2, in the fill and in every step, takes each row's selection in the
        RANGE form (fused/layer_attn AttnLayer.set_ranges): the positions [max(start, top + 1 - topk), top] of the
        row's conversation, top = the row's own position as the descriptor's positions page holds it when the
        program runs (the pass's page in the fill, the step's own in a step), start = the first position the layer
        has an entry for (``set_draft_starts``: one page of 64 B a chip, written when a row is bound; 0 at first).
        No selection table is read or written then. False: the forms before (the fill reads the table the verify
        pass's last full-indexer layer left; a step a table the host writes before every pass).

        chain: which rows run the draft steps, and what a step reads.
          "rows" (the default with ranges): EVERY live row runs every step, so whichever row turns out to be its
              block's anchor has drafts 2 .. behind its fill's draft. A step writes NOTHING to the layer's cache
              (its P1 is built on a positions page that is idle for every row) and reads what its row's fill read:
              the entries up to the row's own position in the verify pass (its P2 IS the fill's P2: the pass's
              positions page), not the entries of the draft positions before it. Only its RoPE tiles are the
              step's own (position + i). Host control (the log g50d_ctl_appendless): A_2 / A_3
              1.579 / 2.144 against 1.585 / 2.171 with the reference's chain. No accept kernel, nothing stale in
              the cache, nothing for the host to say per pass (the steps' rows are the pass's rows).
          "last": only the rows ``set_step_rows`` names (a block's last row) run the steps, one position further a
              step, appending the layer's entry there and reading up to it (the reference's chain): the chain is
              the conversation's only when the block was accepted whole.

        split (None: HY4_DM_TAIL_SPLIT=1; chain "rows" with steps): the pass's trace ends with the HEAD, and the fill
        and the draft steps are two traces of their own, queued behind it without the host in between. A pass then
        runs the steps only when a block wants more than one draft (``set_draft_level``; ``decode_blocks`` sets it
        from the blocks' ``want``): in the "rows" chain a step writes nothing to the layer's cache, so a pass
        without them leaves the device exactly as a pass with them, minus the steps' ids. The fill always runs (it
        appends the layer's entry of the pass's positions)."""
        assert self.mtp and self.steps == 0 and self.programs is None and self.draft_passes == 0
        assert self.mtp_state.sel is None and 0 <= int(steps) <= len(block.step_projs), steps
        self.draft_block = block
        # the block input's status words are a range of the MoE hub core's arena copy and must be at rest between
        # programs; with the second fabric link (fused/layer_attn AttnLayer(link2=)) the attention's P2 stages its
        # second sender's ops in ranges of the same core's copy
        from models.experimental.hy4_preview.fused.layer_attn import program as attn_program

        if tuple(self.st.hub) == attn_program.SENDER2:
            lo, hi = block.status_offset, block.status_offset + block.status_bytes
            for attn in (self.st.a, self.st.a16):
                for off, n in [] if attn is None else attn.s2_ranges():
                    assert (
                        hi <= off or off + n <= lo
                    ), f"the block input's status words {lo, hi} under P2's staging {off, n}"
        self.draft_ranges = bool(ranges)
        self.draft_chain = chain or ("rows" if self.draft_ranges else "last")
        assert self.draft_chain in ("rows", "last") and (self.draft_chain == "last" or self.draft_ranges), chain
        if self.draft_ranges:
            a = self.st._set_of(self.mtp_state)
            self.draft_starts_page = a.page16([0] * ROWS, starts=True)
            self.draft_idle = a.page16([IDLE] * ROWS + [0] * ROWS)  # (a positions page on which no row appends)
        assert int(steps) <= 2 or self.rpack is None, "the packs have slots for two draft steps"
        self.draft_steps = []
        for _ in range(int(steps)):  # (a loop: a step's pack slots are numbered by the steps made before it)
            self.draft_steps.append(self._new_draft_step())
        if split is None:
            split = os.environ.get("HY4_DM_TAIL_SPLIT", "0") == "1"
        self.tail_split = bool(split) and self.traced and self.draft_chain == "rows" and bool(self.draft_steps)
        if self.draft_steps:
            self._write_step_rows({})

    def set_draft_level(self, level: int = 2) -> None:
        """split=True: how much of the draft tail the NEXT passes run: 1: the fill (one draft a row), 2: the fill and
        the draft steps (the default). Without split every pass runs the whole tail and this does nothing."""
        assert level in (1, 2), level
        self._tail_level = int(level) if self.tail_split else 2

    def _new_draft_step(self) -> dict:
        """A draft step's own tensors: what the MTP layer's P1 and P2 take from the pass's (positions, the RoPE tiles
        of the query hub and of the append, the selection table) and the id tensor its head writes."""
        from models.experimental.hy4_preview.fused.layer_attn import program as A
        from models.experimental.hy4_preview.fused.layer_common import transport as tp

        mesh, a = self.mesh, self.st._set_of(self.mtp_state)
        dram = lambda shape, dtype, layout: ttnn.from_torch(
            torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.bfloat16 else torch.int32),
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        # chain "rows" with the inputs on the device: a step's RoPE tiles ARE the pass's (its kernel in the step's IN
        # program writes them right before the step's P1; the pass's next IN writes them again): no L1 of a step's own
        shared = self.feed is not None and self.draft_chain == "rows"
        step = {
            "rope": a.rope if shared else tp.core_buffer(mesh, [A.QUERY_HUB], 2 * a.lay.row_tile),
            "cs": a.cs if shared else dram(tuple(a.cs.shape), ttnn.bfloat16, ttnn.TILE_LAYOUT),
            "positions": dram(tuple(a.positions.shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            # (the range form reads no table: the step's selection is its positions page and the starts page)
            "sel": None
            if self.draft_ranges
            else dram((1, 1, 1 + ROWS, self.cfg.topk), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT),
            "ids": EF.id_tensor(mesh) if self.rpack is None else self.rpack.view(2 + len(self.draft_steps)),
            "programs": None,
            "sin": None,
        }
        if self.feed is not None:
            # feed=True: the step's positions and RoPE tiles are made on the chips as the pass's are: a step page of
            # its own (the step's rows' positions; they advance as the pass's rows do), the pass's RoPE table, the
            # kernel in the step's IN program. No L1 tensor of a step is then written by the host.
            targets = dict(rope=step["rope"], positions=step["positions"], cs=step["cs"], step=None)
            step["sin"] = EF.StepInputs(
                mesh, A.QUERY_HUB, targets, self.max_positions, chips=list(self.st.topo.chips), table=self.sin.table,
                page=None if self.wpack is None else self.wpack.view(1 + len(self.draft_steps)),
            )  # fmt: skip
        return step

    @contextlib.contextmanager
    def _as_step(self, step, positions=None):
        """The MTP layer's program set with a draft step's tensors in place of the pass's: the AttnLayer takes
        ``positions``, ``cs`` and ``rope`` from its attributes whenever it writes them or builds a descriptor, the
        Stack the layer's selection table from the LayerState."""
        a, state = self.st._set_of(self.mtp_state), self.mtp_state
        keep = (a.rope, a.cs, a.positions, state.sel)
        a.rope, a.cs, state.sel = step["rope"], step["cs"], step["sel"]
        a.positions = step["positions"] if positions is None else positions
        try:
            yield a
        finally:
            a.rope, a.cs, a.positions, state.sel = keep

    def set_step_rows(self, rows: dict, advance=None) -> float:
        """Which rows run the pass's draft steps: {row: the position it runs in the verify pass}. Step i (1 ..) runs
        such a row at position + i on the layer's own output and draft of step i - 1 (the fill is step 0), appends
        the layer's entry there and reads the entries of the newest ``topk`` positions up to it. A row whose step
        position lies beyond what its table maps idles from that step on. For a row's chain to be of use the row
        must be its block's anchor (the last row whose token was right): the caller gives each block's LAST row and
        uses the chain when every draft of the block was accepted. The host's writes a step, before a pass: the
        selection table (74 KB a chip) unless the draft form is the range one (set_draft_input(ranges=True): none), and
          feed=True:  the step's page (192 B a chip) when its rows' positions are not what the chips hold. advance:
                      what each row advances by after a pass (set_advance's list: a block's width), so a block of
                      the same width behind an all-accepted one needs no write
          feed=False: the positions (64 B) and the RoPE tiles (2 x 1 KB of L1: host-written L1 a prefill pass's
                      restore would have to know).
        Returns the seconds they took. chain="rows": nothing to say (every live row of a pass runs the steps: the
        pass's own inputs name them): this call does nothing."""
        assert self.draft_steps, "set_draft_input(block, steps=1 or 2)"
        if self.draft_chain == "rows":
            return 0.0
        return self._write_step_rows(rows, advance)

    def _write_step_rows(self, rows: dict, advance=None) -> float:
        rows = {int(r): int(p) for r, p in rows.items()}
        same = rows == self._step_rows
        if same and (self.feed is None or not rows):
            return 0.0
        advance = [1] * ROWS if advance is None else [int(v) for v in advance]
        t0 = time.perf_counter()
        self._step_live = []
        for i, step in enumerate(self.draft_steps, start=1):
            pos, visible = [IDLE] * ROWS, [None] * ROWS
            for r, p in rows.items():
                q = p + i
                limit = self.max_positions
                if self._bound is not None and self._bound[r] is not None:
                    limit = min(limit, len(self._bound[r]) * kv_frames.FRAME_TOKENS)
                if q < limit:
                    pos[r], visible[r] = q, (max(int(self.draft_start[r]), q - self.cfg.topk + 1), q)
            if step["sin"] is not None:
                if advance != step["sin"].steps or pos != step["sin"].held:
                    step["sin"].write([None if p == IDLE else p for p in pos], steps=advance)
            else:
                cos, sin = rope_cos_sin(torch.tensor([0 if p == IDLE else p for p in pos]), self.acfg)
                with self._as_step(step) as a:
                    a.set_positions(pos)
                    a.set_rope(*frames.rope_tables(cos, sin))
            if not same and step["sel"] is not None:
                host = ttnn.from_host_shards(self._selection_shards(visible), self.mesh.shape)
                ttnn.copy_host_to_device_tensor(host, step["sel"])
            self._step_live.append({r for r in range(ROWS) if pos[r] != IDLE})
        self._step_rows = rows
        self.host_s["step rows"] = self.host_s.get("step rows", 0.0) + time.perf_counter() - t0
        return time.perf_counter() - t0

    def set_draft_starts(self, starts) -> None:
        """starts[r]: the first position of row r's conversation the MTP layer has an entry for (0: its passes ran
        from the conversation's start; a prompt that came from the prefill stack: the first position a decode pass
        ran). Rows of a block: the same value. When a row is bound (with set_tables). The same as assigning
        ``draft_start[r]``: the next pass takes the values (range form: one host write of 64 B a chip when a value
        is not what the chips' page holds, the 8 values in words 8 .. 15; table form: the host's tables take them)."""
        starts = [int(v) for v in starts]
        assert len(starts) == ROWS, starts
        if starts != self.draft_start:
            self.draft_start = starts
            self._step_rows = None  # (the steps' tables of the table form hold the starts)

    def _sync_starts(self) -> None:
        """Before a pass: the chips' starts page as ``draft_start`` says (the range form)."""
        starts = [int(v) for v in self.draft_start]
        if starts == self._starts_page:
            return
        assert all(0 <= v < self.max_positions for v in starts), starts
        page = torch.tensor([0] * 8 + starts, dtype=torch.int32).reshape(1, 1, 1, 16)
        host = ttnn.from_torch(
            page, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)
        )
        ttnn.copy_host_to_device_tensor(host, self.draft_starts_page)
        self._starts_page = starts
        self.starts_writes += 1

    def _draft_tail(self):
        if self.draft_programs is None:
            self.draft_programs = self._draft_programs(post=True)
            for step in self.draft_steps:
                if self.draft_chain == "rows":
                    # P1 with the step's RoPE tiles on a positions page that is idle for every row (no append); P2
                    # and the MLP program are the fill's (the same rows of the cache: the pass's positions page)
                    with self._as_step(step, positions=self.draft_idle):
                        step["programs"] = self._draft_programs(post=True)[:1] + self.draft_programs[1:]
                else:
                    with self._as_step(step):  # (the MLP program is the fill's: nothing of it is the step's own)
                        step["programs"] = self._draft_programs(post=True)[:2] + self.draft_programs[2:]
        self._tail_fill()
        self._tail_steps()

    def _tail_fill(self):
        """The fill: the block input from the HEAD's ids, the MTP layer, the draft head (after _draft_tail built the
        programs: the model's first pass)."""
        self.draft_block.launch(self.ids_out)
        Stack.launch(self.draft_programs)
        self.draft_head.launch(self.draft_ids, None)

    def _tail_steps(self):
        ids = self.draft_ids
        for i, step in enumerate(self.draft_steps):
            self.draft_block.launch_step(i, ids, step=step["sin"])
            Stack.launch(step["programs"])
            ids = step["ids"]
            self.draft_head.launch(ids, None)

    def read_drafts(self) -> list:
        """The 8 rows' drafts of the last pass (set_draft_input): row r's is its greedy id of the token two
        positions behind its own; of use for the anchor row of a block (the last row whose token was right)."""
        assert self.draft_block is not None
        return self._read_root(self.draft_ids)

    def _read_root(self, tensor) -> list:
        """EF.read_ids(tensor, chip=self.root) with the root's device tensor kept."""
        if isinstance(tensor, EF.PageView):  # (HY4_DM_PACK: from the pass's one read; a read of its own otherwise)
            words, step = self._pack_read
            if step != self.steps or words is None:
                words = tensor.pack.read(self.root)
            return [int(v) for v in words[EF._DRAM_BANKS * tensor.slot][:ROWS]]
        key = id(tensor)
        root = self._root_tensors.get(key)
        if root is None:
            root = self._root_tensors[key] = ttnn.get_device_tensors(tensor)[self.root]
        words = ttnn.to_torch(root).to(torch.int64).flatten() & 0xFFFFFFFF
        return [int(v) for v in words[:ROWS]]

    def read_draft_steps(self) -> list:
        """Per draft step the 8 rows' ids: step i's id of a row that ran it (set_step_rows) is the draft of the
        token 2 + i positions behind the row's own; None for a row that did not run it."""
        out = []
        for step, live in zip(self.draft_steps, self._step_live):
            ids = self._read_root(step["ids"]) if live else [None] * ROWS
            out.append([ids[r] if r in live else None for r in range(ROWS)])
        return out

    @property
    def max_block(self) -> int:
        """Rows of the widest verify block a pass's drafts can feed: 1 + the drafts a pass makes (fill + steps). The
        DFly2 form: plan.MAX_WIDTH (7: dfly_block_size)."""
        if self.dfly:
            from models.experimental.hy4_preview.fused.mtp import plan as MP

            return MP.MAX_WIDTH
        return 1 + (self.draft_block is not None) + len(self.draft_steps)

    def decode_blocks(self, blocks) -> list:
        """ONE pass of verify blocks with the draft inside it (set_draft_input), in the serving loop's terms
        (fused/serve/engine.py Block / BlockResult; ``BoardEngine.decode_blocks`` is
        ``[BlockResult(*r) for r in model.decode_blocks(blocks)]``). blocks: objects with ``rows`` (the block's
        token rows, in order), ``token`` (the last committed token, at ``position`` P), ``drafts`` (the tokens of
        rows 1 .., at P + 1 ..), ``want`` (drafts the next block can use). The rows of a block must carry the same
        frame list (set_tables); rows of no block idle. Returns per block (accepted, tokens, drafts): a = the leading
        drafts that equal the model's token one row before; the a + 1 committed tokens (rows 0 .. a's greedy ids);
        the next block's drafts: the MTP layer's id at the anchor row a, and, when the anchor is the block's LAST
        row (every draft was right) and the model has draft steps, the steps' ids of that row behind it (at most
        ``want`` in all, ``max_block`` - 1).
        The host's part of the pass is this method: the rows' positions, the step rows' three writes a step, one
        ``step`` (its input writes, the trace, the id read), the drafts' reads, the walk.
        The DFly2 form (dfly=True): _decode_blocks_dfly."""
        if self.dfly:
            return self._decode_blocks_dfly(blocks)
        assert self.draft_block is not None, "DecodeModel(mtp=True).set_draft_input first"
        tokens, positions = [None] * ROWS, [0] * ROWS
        for b in blocks:
            assert len(b.rows) == 1 + len(b.drafts), (b.rows, b.drafts)
            for j, r in enumerate(b.rows):
                assert tokens[r] is None, f"row {r} is in two blocks"
                tokens[r] = int(b.token) if j == 0 else int(b.drafts[j - 1])
                positions[r] = int(b.position) + j
                self.bind_row(r, positions[r])
        forced = [None] * ROWS
        for b in blocks:  # (a block may say ``forced``: the token behind row j where it is not the model's to choose,
            # a prompt's tail fed by decode passes: that row's fill takes it instead of the head's id)
            for j, t in enumerate(getattr(b, "forced", None) or ()):
                forced[b.rows[j]] = None if t is None else int(t)
        self.draft_block.set_forced(forced)
        advance = [1] * ROWS
        for b in blocks:  # (every draft accepted: the next block of the same width starts len(rows) further on)
            for r in b.rows:
                advance[r] = len(b.rows)
        self.set_advance(advance)
        if self.draft_steps:
            self.set_step_rows({b.rows[-1]: positions[b.rows[-1]] for b in blocks if int(b.want) > 1}, advance)
        if self.tail_split:  # (the draft steps only when a block can use more than the fill's draft)
            self.set_draft_level(2 if any(int(b.want) > 1 for b in blocks) else 1)
        ids = self.step(tokens, positions)
        want = any(b.want for b in blocks)
        drafts = self.read_drafts() if want else None
        chain = self.read_draft_steps() if want and self._step_rows and self._tail_ran >= 2 else []
        out = []
        for b in blocks:
            a = 0
            while a < len(b.drafts) and int(b.drafts[a]) == ids[b.rows[a]]:
                a += 1
            nxt = ()
            if b.want and drafts is not None:
                nxt = (int(drafts[b.rows[a]]),)
                if self.draft_chain == "rows" or a == len(b.drafts):  # (the anchor row ran the steps)
                    for c in chain:
                        if c[b.rows[a]] is None:
                            break
                        nxt += (int(c[b.rows[a]]),)
                nxt = nxt[: int(b.want)]
            out.append((a, tuple(ids[r] for r in b.rows[: a + 1]), nxt))
        return out

    # ------------------------------------------------------------------------------------------ the DFly2 form
    # DecodeModel(dfly=True): tencent/Hy4's backbone on the decode side (no MTP layer; spec 2.1, 3.1, 3.6). Verify
    # blocks of up to 7 rows; nothing behind the HEAD yet (the drafter's section comes at the head of the pass, WP3 ..
    # WP8). With the walk (decode_blocks_walk, walk.py DflyWalkDriver, embed_hub.cpp HY4_IN_WALK == 2) a block's
    # later rows are DRAFT rows: their tokens are the draft page's (set_draft_page / walk_drafts: host-written until
    # the drafter's steps write it, WP7), in a device pass and in a host-written one; every row carries its block's
    # source row (the read pack's slot 2). Without the walk every token is the host's (_decode_blocks_dfly). The step
    # pages carry the rows' M-RoPE deltas (set_rope_deltas; 0 for text).
    def _decode_blocks_dfly(self, blocks) -> list:
        """decode_blocks in the DFly2 form, as a pass the host writes whole: blocks of up to max_block rows, every
        row's token the host's: ``token`` at ``position``, then either ``drafts`` at position + 1 .. (a test's
        oracle or wrong drafts, until the drafter is on the device, WP7; compared by the accept rule) or ``forced``
        (Block.forced, a prompt-forced block, spec 3.6.4: no accept rule, plan.py's forced result). No draft tail
        runs. Returns per block (accepted, the accepted + 1 committed tokens, ()). The device's own DRAFT rows are
        the walk's (decode_blocks_walk: walk.py DflyWalkDriver)."""
        from models.experimental.hy4_preview.fused.model import walk as W
        from models.experimental.hy4_preview.fused.mtp import plan as MP

        tokens, positions = [None] * ROWS, [0] * ROWS
        advance = [1] * ROWS
        for b in blocks:
            drafts, forced = tuple(b.drafts), W._forced(b)
            assert not (drafts and forced), f"rows {b.rows}: drafts and a prompt's tokens in one block"
            later = forced[: len(b.rows) - 1] if forced else drafts
            assert len(b.rows) == 1 + len(later) <= MP.MAX_WIDTH, (b.rows, drafts, forced)
            for j, r in enumerate(b.rows):
                assert tokens[r] is None, f"row {r} is in two blocks"
                tokens[r] = int(b.token) if j == 0 else int(later[j - 1])
                positions[r] = int(b.position) + j
                advance[r] = len(b.rows)  # (every draft accepted: the next block of the same width needs no write)
                self.bind_row(r, positions[r])
        self.set_advance(advance)
        ids = self.step(tokens, positions)
        out = []
        for b in blocks:
            forced = W._forced(b)
            if forced:
                a, committed = W.forced_result(forced, [ids[r] for r in b.rows])
                out.append((a, committed, ()))
                continue
            a = MP.accepted_count(b.drafts, [ids[r] for r in b.rows[:-1]])
            out.append((a, tuple(ids[r] for r in b.rows[: a + 1]), ()))
        return out

    # ------------------------------------------------------------------------------------------ the walk on the device
    # DecodeModel(walk=True) / HY4_DM_WALK=1 (fused/model/walk.py: the pages, the walk, WalkDriver). The root does the
    # acceptance walk of pass N in pass N + 1's IN program (kernels/embed_hub.cpp HY4_IN_WALK): tokens and positions
    # of every row from the read pack's ids and the walk page, sent to every chip in the 64 B the gather broadcasts
    # anyway; every chip's hub writes the positions into its step pages and releases its step kernel. So a pass whose
    # layout is the pass before's needs NO host write, and ``decode_blocks_walk(blocks, ahead=True)`` queues it right
    # behind the read of the pass before: the host's walk, the tokens' way to the client and the loop's bookkeeping
    # run while it runs. Every pass that was not queued that way is HOST-WRITTEN: every row forced (token and
    # position), the walk page whole, one flush: ``step`` and ``decode_blocks`` as they are go through _inputs' walk
    # branch (a plain pass: one row a block). What the device keeps between launches for this: the walk page, the
    # forced page, the step pages and the read pack (DRAM, host-readable; the root clears the forced page behind a
    # pass that took it); the hub's count for the step kernel is taken within the launch (the MLP transport's word
    # W_GATHER on the query hub core: at rest between programs, read by status()). Nothing in L1.
    def _walk_inputs(self, tokens, pos) -> None:
        """_inputs with walk=True: the pass is the host's, whole. From decode_blocks_walk: the driver's pages (the
        blocks' wiring and limits); a plain pass: one row a block, no limit."""
        from models.experimental.hy4_preview.fused.model import walk as W

        if self._foreign:  # (replays from outside: every page is written again here anyway)
            self._foreign = False
            for step in self.draft_steps:
                step["sin"].held = None
        self.sin.write(pos, steps=[1] * ROWS)  # (the pack's image of the step page; the hubs write its positions)
        image, self._walk_image = self._walk_image, None
        if image is None:
            assert not self.wd.in_flight, "a pass is queued ahead: decode_blocks_walk collects it (or drop_flight)"
            wiring = [W.wiring_word(r, 0, 1) if p is not None else 0 for r, p in enumerate(pos)]
            if self.dfly:  # (a plain pass: every live row a TOKEN row of a block of one, no source)
                if self._r4:  # (no block wider than one row: no section, R4; warm_section: the build's warm-up)
                    self.drafter.set_steps(self._warm_steps)
                kinds = [W.KIND_TOKEN if p is not None else W.KIND_IDLE for p in pos]
                page, forced, source, fed = W.dfly_host_page(
                    tokens, pos, kinds, [None] * ROWS, wiring, [W.IDLE_FROM - 1] * ROWS, sticky=self._walk_sticky
                )
                image, self._dfly_pass = (page, forced, source), fed
            else:
                image = W.host_page(tokens, pos, wiring, [W.IDLE_FROM - 1] * ROWS, sticky=self._walk_sticky)[:2]
        self._walk_page, self._walk_forced = list(image[0]), list(image[1])
        if self.dfly:
            self._walk_source = list(image[2])
        self.wpack.touch()
        self.feed.writes["force"] += 1

    def _walk_time_pass(self, replays: int, level=None) -> float:
        """time_pass with walk=True: the last pass again ``replays`` times as a host-written pass whose forced page
        is STICKY (the root leaves it: every replay takes the same tokens and positions and writes the same pages).
        The next pass is host-written (every pass that is not queued ahead is)."""
        from models.experimental.hy4_preview.fused.model import walk as W

        assert not self.wd.in_flight, "a pass is queued ahead: collect it before the replays"
        tokens, pos = self._pass
        if self.dfly and self._r4:
            # (the drafter on the device, R4: every replay runs the section again, which drafts from the state the
            # pass's own keep rewrote; so every live row is forced to the token it RAN (the read pack's fed page of
            # the pass, read by walk_collect): the verify writes the KV rows, the kept rows and the snapshots again
            # with what they hold, and nobody reads the section's drafts. walk.dfly_probe_page)
            fed = getattr(self, "_ran_fed", None)
            assert fed is not None, "time_pass behind a pass that was read (not behind drop_flight, not on the mock)"
            page, forced, source, _ = W.dfly_probe_page(
                self._dfly_pass, fed, self._walk_page[16:24], self._walk_page[24:32]
            )
            self._walk_source = source
        elif self.dfly:  # (the same rows and kinds: a DRAFT row takes the draft page the HOST wrote, at every replay)
            tokens, pos, kinds, src = self._dfly_pass
            live = [p < W.IDLE_FROM for p in pos]
            page, forced, source, _ = W.dfly_host_page(
                tokens, [p if ok else None for p, ok in zip(pos, live)], kinds,
                [v if v != W.NONE else None for v in src], self._walk_page[16:24], self._walk_page[24:32], sticky=True,
            )  # fmt: skip
            self._walk_source = source
        else:
            page, forced, _ = W.host_page(tokens, pos, self._walk_page[16:24], self._walk_page[24:32], sticky=True)
        self._walk_page, self._walk_forced = page, forced
        self.wpack.touch()
        self._flush_pack()
        ttnn.synchronize_device(self.mesh)
        t0 = time.perf_counter()
        for _ in range(replays):
            self._replay(self._tail_ran if level is None else level)
        ttnn.synchronize_device(self.mesh)
        ms = 1e3 * (time.perf_counter() - t0) / replays
        self.sin.passes += replays
        self._foreign = True
        return ms

    @property
    def in_flight(self) -> bool:
        """walk=True: a pass is queued ahead and not read (the next device call must be decode_blocks_walk, which
        collects it, or drop_flight)."""
        return self.wd is not None and self.wd.in_flight

    def drop_flight(self) -> int:
        """The pass queued ahead runs for nobody (every request of it has ended): wait for it, read nothing. Returns
        the rows it ran (stale rows)."""
        self._ran_fed = None  # (the pass that ran last was read by nobody: no probe behind it, time_pass)
        return 0 if self.wd is None else self.wd.drop()

    def walk_stats(self) -> dict:
        """The walk's counters (WalkDriver.c); the DFly2 form also ``ahead_writes``: host writes of the pack in front
        of a pass queued ahead (0 when the drafts are the device's)."""
        if self.wd is None:
            return {}
        return dict(self.wd.c, ahead_writes=self.ahead_writes) if self.dfly else dict(self.wd.c)

    def decode_blocks_walk(self, blocks, ahead=False) -> list:
        """decode_blocks with walk=True: ONE pass of verify blocks, (accepted, tokens, drafts) per block as there.
        A pass queued ahead by the call before IS this pass (nothing is written; its rows are checked against
        ``blocks`` and against what the device says it fed); otherwise the pass is host-written. ahead: queue the
        NEXT pass right behind this pass's read (True, or a function asked behind the read; the caller's word that
        the next device call is a decode pass on
        the same layout and tables: nothing may be written or run before it is collected; a block of it whose
        request ended meanwhile is simply left out of the next call: its rows ran stale, above the committed
        position). Blocks carry ``last`` (the request's last position) and their layout's rows are rows[0] ..
        rows[0] + want. The DFly2 form with the drafter on the device (Drafter.per_pass, WP8): a block's later rows
        are DRAFT rows the pass drafts itself, ``src`` names its source row (R3); the driver hands every pass's S to
        the model (walk_steps), whose pass is then its traces (section, S steps, verify; or the verify alone)."""
        assert self.walk, "DecodeModel(walk=True) / HY4_DM_WALK=1"
        # (a model without the draft tail walks alike: the read pack's draft pages are then whoever's wrote them,
        # mtp/tests/test_blocks.py phase walk)
        self._walk_level = (2 if any(int(b.want) > 1 for b in blocks) else 1) if self.tail_split else 2
        can = (self.traced and self._trace_id is not None) or (self.ahead_untraced and not self.traced)
        # (R4, WP8: a traced model queues ahead from its first pass on; _r4_pass compiles or captures a form there)
        can = can or (self._r4 and self.traced and self.walk_probe is None)
        can = can and not is_mock()
        return self.wd.decode_blocks(blocks, ahead if can else False)

    def walk_write(self, blocks, tokens, positions, page, forced, rows, source=None) -> dict:
        """WalkDriver: the host-written pass, queued. source (the DFly2 form): the host's source page; a DRAFT row
        comes with a position and token None (its token is the draft page's: a placeholder 0 is booked for it)."""
        for b in blocks:
            for j, r in enumerate(b.rows):
                self.bind_row(r, int(b.position) + j)
        if self.draft_block is not None:
            self.draft_block.set_forced([None] * ROWS)
        self.set_advance(None)
        self._walk_image, self._walk_rows = (page, forced), set(rows)
        if self.dfly:
            from models.experimental.hy4_preview.fused.model import walk as W

            assert source is not None, "the DFly2 form's host-written pass carries the source page"
            self._walk_image = (page, forced, source)
            self._dfly_pass = W.dfly_walk(page, [0] * ROWS, forced, source)
            tokens = [0 if t is None and p is not None else t for t, p in zip(tokens, positions)]
        positions = [0 if p is None else int(p) for p in positions]
        untraced = not self.traced or self._trace_id is None or is_mock()
        if self._r4:  # (WP8: _r4_pass compiles, captures or replays; a probe runs program by program)
            untraced = not self.traced or is_mock() or self.walk_probe is not None
        if untraced:
            # (the passes that compile and capture, and the mock: the pass runs inside _step, whole tail)
            self.set_draft_level(2)
            self._step(tokens, positions, after=self.walk_probe)
            return {"words": None if is_mock() else self.feed.last_read, "level": self._tail_ran}
        if self.tail_split:
            self.set_draft_level(self._walk_level)
        self._inputs(tokens, positions)
        self._flush_pack()
        h = self._walk_queue(self._tail_level)
        self.walk_fed(h, *self._pass)
        return h

    def _walk_queue(self, level: int) -> dict:
        t0 = time.perf_counter()
        if self._r4 and self.traced and self.walk_probe is None:  # (WP8: the pass's traces, no host write)
            self._r4_pass()
        elif self._trace_id is None:  # (ahead_untraced: the same programs launched, no host write)
            assert self.ahead_untraced and not self.traced
            self._launch(self.walk_probe)
        else:
            self._replay(level)
        self._tail_ran = level
        self.feed.queued()  # (the host's count of the step page's passes; no write: nothing is forced through it)
        if self.draft_block is not None and level >= 2:
            for step in self.draft_steps:
                step["sin"].queued()
        self.steps += 1
        return {"t0": t0, "level": level, "step": self.steps}

    def walk_queue(self) -> dict:
        """WalkDriver: the next pass as the device's pages make it, queued: no host write. The DFly2 form until
        WP7: a draft page the host wrote for it (walk_drafts) goes out first, in ONE write of the pack, whose walk
        page is then the driver's mirror of the root's (the pass before is read: the device is at rest)."""
        if self.dfly and self.wpack.dirty:
            self._walk_page = list(self.wd.page)
            self._flush_pack()
            self.ahead_writes += 1
        return self._walk_queue(self._walk_level)

    def walk_fed(self, h, tokens, positions) -> None:
        """WalkDriver: what the queued pass h runs (None: an idle row; the DFly2 form: a DRAFT row's token is 0, the
        pass's own draft)."""
        self._pass = (list(tokens), list(positions))
        h["live"] = sum(p is not None for p in positions)
        h["active"] = [p is not None for p in positions]
        for r, p in enumerate(positions):
            if p is not None:
                self._next[r] = int(p) + 1

    def walk_collect(self, h):
        """WalkDriver: the wait for pass h (the spin, the blocking read) and its ONE read: the read pack's five pages.
        Then the pass's checks (_check_pass): an id outside the vocabulary or a status that is not at rest raises
        here, with nothing queued behind the pass."""
        from models.experimental.hy4_preview.fused.model import walk as W

        if "words" in h:
            words = h["words"]
        else:
            spin, live = self.spin, h["live"]
            if spin is not None:
                until = h["t0"] + spin.target(live)
                while time.perf_counter() < until:
                    pass
            if self.sync_before_read:
                ttnn.synchronize_device(self.mesh)
            self._last = self.feed.read()
            now = time.perf_counter()
            self.last_wait_s, self.last_read_t = now - h["t0"], now  # (from the pass queued to its ids on the host)
            self._pack_read = (self.feed.last_read, self.steps)
            if spin is not None:
                spin.note(live, now - h["t0"])
            words = self.feed.last_read
            # (the pass's checks, as _step makes them: nothing is queued behind this pass yet, the device is at rest;
            # a pass that compiled or was captured went through _step and was checked there)
            self._check_pass(self._last, h["active"], now - h["t0"], h["step"])
        steps = len(self.draft_steps) if h["level"] >= 2 else 0
        if self.dfly:  # (HEAD's ids | what the pass fed | the rows' sources)
            if words is None:
                self._ran_fed = None
                return W.Read2([0] * EF.ID_WORDS, None, None)
            page = lambda slot: words[EF._DRAM_BANKS * slot].tolist()
            self._ran_fed = page(1)  # (the last pass read: what its rows ran, for a probe's replays: time_pass)
            return W.Read2(page(0), page(1), page(2))
        if words is None:  # (the mock: no device behind the read)
            zero = [0] * EF.ID_WORDS
            return W.Read(zero, zero, zero, zero, None, steps)
        page = lambda slot: words[EF._DRAM_BANKS * slot].tolist()
        return W.Read(page(0), page(1), page(2), page(3), page(4), steps)

    def walk_mirror(self, fed) -> None:
        """DflyWalkDriver: the host's mirror of the pass it queued ahead (tokens, positions, kinds, sources): what
        time_pass replays."""
        self._dfly_pass = tuple(list(v) for v in fed)

    def walk_drafts(self, words) -> None:
        """DflyWalkDriver (the DFly2 form): the draft page's 8 words, the draft ids of the DRAFT rows by the row,
        written with the next pass's flush (host-written until the drafter's steps make the page, WP7). The same as
        set_draft_page."""
        self.set_draft_page(words)

    def set_draft_page(self, words) -> None:
        """The DFly2 form with the walk: the draft page's words (row r: the draft id a DRAFT row r feeds; None: 0),
        taken by the next pass (a host write of the pack; until WP7 the only source of the drafts)."""
        assert self.dfly and self.walk, "DecodeModel(dfly=True, walk=True)"
        assert not self.wd.in_flight, "a pass is queued ahead: its draft page is the one it was queued with"
        words = [0 if v is None else int(v) for v in words]
        assert len(words) <= ROWS and all(0 <= v < self.vocab for v in words), words
        page = words + [0] * (16 - len(words))
        if page != self._draft_page:
            self._draft_page = page
            self.wpack.touch()

    def set_rope_deltas(self, deltas) -> None:
        """The DFly2 form (feed): the 8 rows' M-RoPE deltas (spec 2.3; text: 0), taken by the next pass. The
        positions, the contexts and the store's addresses stay the token index."""
        assert self.dfly and self.sin is not None and self.sin.deltas is not None, "DecodeModel(dfly=True) with feed"
        self.sin.set_deltas(deltas)
        if self.wpack is None:
            self.sin.held = None  # (a page of its own: the next pass's inputs write it whole)

    def walk_step_live(self, row: int, position: int, i: int) -> bool:
        """WalkDriver: a row at ``position`` ran draft step i (its step position lies in what its table maps:
        _write_step_rows's rule)."""
        limit = self.max_positions
        if self._bound is not None and self._bound[row] is not None:
            limit = min(limit, len(self._bound[row]) * kv_frames.FRAME_TOKENS)
        return int(position) + int(i) < limit

    def walk_limit(self, row: int) -> int:
        """WalkDriver: the last position row ``row`` can run: the last one its frame table maps (_inputs' rule for a
        host-written pass; a row no table was written for: max_positions - 1). The driver puts no block's limit
        beyond it, so a pass the device makes itself idles a row there instead of running it without a frame."""
        limit = self.max_positions
        if self._bound is not None and self._bound[row] is not None:
            limit = min(limit, len(self._bound[row]) * kv_frames.FRAME_TOKENS)
        return limit - 1

    def walk_sync(self) -> None:
        ttnn.synchronize_device(self.mesh)

    def read_hidden(self):
        """[8, 6144]: the rows' final normed hidden of the last verify pass, as the HEAD's hub on the root took it
        (BF16 values). A host read of the root's arena (20 ms)."""
        t0 = time.perf_counter()
        ttnn.synchronize_device(self.mesh)
        x = self.head.read_hub(self.st.topo.root)["x"]
        self.host_s["hidden read"] += time.perf_counter() - t0
        return x

    def _selection_shards(self, visible):
        """visible[r]: None, or (lo, hi): row r sees the layer's entries of positions lo .. hi of its conversation.
        -> one host tensor a chip: the chip's selection table (ids = stripe rows of the conversation)."""
        topk, chips = self.cfg.topk, self.mesh.get_num_devices()
        tables = torch.zeros(chips, 1 + ROWS, topk, dtype=torch.int32)
        for r, span in enumerate(visible):
            if span is None:
                continue
            lo, hi = int(span[0]), int(span[1])
            assert 0 <= lo <= hi < self.max_positions and hi - lo < topk, (r, span)
            p = torch.arange(lo, hi + 1)
            chip = (p // kv_frames.STRIPE_BLOCK) % kv_frames.CHIPS
            row = (p // kv_frames.PERIOD) * kv_frames.STRIPE_BLOCK + p % kv_frames.STRIPE_BLOCK
            for c in chip.unique().tolist():
                ids = row[chip == c]
                tables[c, 0, r] = ids.numel()
                tables[c, 1 + r, : ids.numel()] = ids.to(torch.int32)
        return [
            ttnn.from_torch(tables[c][None, None], dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            for c in range(chips)
        ]

    def _draft_programs(self, post: bool):
        """[(name, io, descriptor)] of the MTP layer's P1, P2 and MLP program. post: P1's leading pass adds the F on
        the site cores to the streams (a block input the device left there); False: the streams as the host wrote
        them. Its P1 is built to FETCH its site's entry (not to read it from the site chain's arena range: programs
        that are not an MLP program lie between layer N - 1's and this P1)."""
        st, state = self.st, self.mtp_state
        a = st._set_of(state)
        if getattr(self, "mtp_p1_resident", False) and post:
            # (HY4_TAIL_P1: the entry is in the chain's range: the head before this P1 brought it; unsplit)
            a.site_unsplit_now = True
            if self.draft_block is not None and self.draft_ranges:
                a.set_ranges(self.draft_starts_page)
            try:
                return [(f"{name}[mtp]", io, desc) for name, io, desc in st.layer_programs(state, post=post)]
            finally:
                a.site_unsplit_now = False
                a.set_ranges(None)
        chain, a.site_chain = a.site_chain, False
        if self.draft_block is not None and self.draft_ranges:
            a.set_ranges(self.draft_starts_page)  # (top: a.positions as it is now: the pass's page, or a step's own)
        try:
            return [(f"{name}[mtp]", io, desc) for name, io, desc in st.layer_programs(state, post=post)]
        finally:
            a.site_chain = chain
            a.set_ranges(None)

    def _draft_launch(self):
        if self.draft_programs is None:
            self.draft_programs = self._draft_programs(post=False)
        Stack.launch(self.draft_programs)
        self.draft_head.launch(self.draft_ids, None)

    def draft_pass(self, x, visible=None):
        """The MTP layer over the rows of the last verify pass. x [8, 6144]: the rows' block inputs (a row of no
        interest: zeros), written as the root's streams (x, 0, 0, 0). visible: None: every row reads the selection
        the verify pass's last full-indexer layer left (right when the layer has an entry for every position of
        the conversation); or per row None / (lo, hi), hi the row's own position: the host writes the layer's own
        table. Returns the rows' greedy ids (the drafts), 8 ints. The first call launches program by program (it
        compiles), the second is captured as a trace of its own and is its first replay (a model with trace=True)."""
        assert self.mtp, "DecodeModel(mtp=True)"
        assert self.draft_block is None, "this model's draft pass runs inside the pass (set_draft_input)"
        st, mesh, state = self.st, self.mesh, self.mtp_state
        t0 = time.perf_counter()
        streams = torch.zeros(ROWS, 4, self.ein.site.C)
        streams[:, 0] = x.float()
        st.set_streams(streams)
        t1 = time.perf_counter()
        if visible is not None:
            if self.draft_sel is None:  # (indexer_scan Cut.table's form: row 0 the counts, row 1 + u row u's ids)
                assert self.draft_programs is None, "the layer's own table: from the first draft pass on"
                self.draft_sel = ttnn.from_torch(
                    torch.zeros(1, 1, 1 + ROWS, self.cfg.topk, dtype=torch.int32),
                    dtype=ttnn.uint32,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                )
                state.sel = self.draft_sel
            host = ttnn.from_host_shards(self._selection_shards(visible), mesh.shape)
            ttnn.copy_host_to_device_tensor(host, self.draft_sel)
        else:
            assert state.sel is None, "this model's draft pass has a table of its own: give visible="
        t2 = time.perf_counter()
        self.host_s["streams"] += t1 - t0
        self.host_s["selection"] += t2 - t1
        if not self.traced or self.draft_passes == 0 or is_mock():
            self._draft_launch()
        elif self.draft_trace is None:
            self.draft_trace = ttnn.begin_trace_capture(mesh, cq_id=0)
            try:
                self._draft_launch()
            finally:
                ttnn.end_trace_capture(mesh, self.draft_trace, cq_id=0)
            ttnn.execute_trace(mesh, self.draft_trace, cq_id=0, blocking=False)
        else:
            ttnn.execute_trace(mesh, self.draft_trace, cq_id=0, blocking=False)
        self.draft_passes += 1
        if is_mock():
            return [0] * ROWS
        ttnn.synchronize_device(mesh)
        ids = EF.read_ids(self.draft_ids, chip=self.root)
        self.host_s["draft pass and its ids"] += time.perf_counter() - t2
        return ids

    def time_draft(self, replays=20) -> float:
        """ms of one draft pass on the device: its trace ``replays`` times back to back, one synchronize."""
        assert self.draft_trace is not None
        t0 = time.perf_counter()
        for _ in range(replays):
            ttnn.execute_trace(self.mesh, self.draft_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        return 1e3 * (time.perf_counter() - t0) / replays
