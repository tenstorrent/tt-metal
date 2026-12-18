# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tencent/Hy4-preview on the 8x4 mesh with BOTH ways into a conversation: the prefill stack (up to 4,096 prompt
tokens of one row in one pass, during which no row decodes) and the fused decode step (one token for each of the 8
rows in one pass). Both weight sets are resident; the stack's passes and the decode step are trace replays in one
process (PLAN.md section 24; tests/test_prefill_beside_decode.py is this order as a test).

    model = PrefillDecodeModel.open(layers=78)          # or PrefillDecodeModel(mesh_device, ...) on an open mesh
    model.reset_row(r)                                  # row r's conversation starts empty
    model.prefill(r, ids, 0, n)                         # ONE pass: ids[0:n] at positions [0, n); next position n
    model.reset_row(r, keep=n - 1)                      # the step of the last prompt token gives the first new token
    out = model.step(tokens, positions)                 # as DecodeModel.step

The interface is decode_model.DecodeModel's (rows, max_positions, reset_row, step, read_logits, status, close) plus
``prefill``; a serving loop sees ``supports_prefill``, ``prefill_chunk`` and ``prefill_grid``.

Start-up order (each line after the lines above it):
  a. the prefill stack in trace mode in its tp32 layout, its two caches for 8 rows of max_positions positions, its
     programs compiled with nothing of the decode step in L1
  b. a DRAM ballast holds the range the decode model will take (reserve.DramReserve)
  c. the stack's trace captured
  d. every free DRAM block plugged, the ballast freed: the decode model on the stack's caches (DecodeModel(stores=),
     append "truncate" and the latent scale: the stack's pack cuts toward zero), two warm-up passes of all rows on
     token 0 (the first compiles the step, the second is its capture and first replay), between them the restore
     program made, launched and captured; the plugs freed, every DRAM buffer of the decode side checked to lie in
     the range
A prefill pass is followed by one replay of the restore trace (the stack's programs write L1 the decode step owns),
inside ``prefill``: the caller never sees a state in which a step may not run.

What a row holds after the warm-up: token 0's rows at positions 0 and 1, which the first prefill pass or step of a
conversation overwrites.

The workbench + pool form (``pool_frames=``; fused/kv_store, fused/serve/RESULTS.md section 5): the stack's caches are
ONE user slot of max_positions positions, the WORKBENCH, in which every prefill pass runs; every conversation lives in
a POOL of frames of 8,192 positions (two tensors of ours: the latent rows frame-major, the index keys 8 slots of
max_positions, which is what Stack.set_indexer takes; kv_store/frames.py Store), and the decode model reads and
appends pool frames through the rows' frame tables (DecodeModel(tables=True)). With ``key_slots=`` ("auto" by default)
the index keys are K slots of max_positions, K the fewest that hold the pool: the one reservation "for 8 conversations
of the longest length" is then sized by the pool, and max_positions (the longest ONE conversation) costs the workbench
and K slots instead of 8. The interface is then

    model.copy_in(pairs)                 [(pool frame, workbench frame)]: a conversation's prefix into the workbench
    model.prefill_bench(ids, start, end) ONE pass of the stack in the workbench (then the restore trace)
    model.copy_out(pairs)                [(workbench frame, pool frame)]: the frames the passes wrote
    model.copy_pool(pairs)               [(pool frame, pool frame)]
    model.set_tables(frames)             per decode row the pool frames of its conversation, in order
    model.decode(steps)                  [(row, token, position)] -> the next token of each

each one atomic use of the device (it returns after the device has finished). Start-up order in this form: a. as above
with one user; b. the ballast; b2. the pool allocated (pool_frames="auto": what is free less the pass's work area);
c. the stack's capture; d. as above on the pool, then the three copies (a KvCopy program a kind, launched once and
captured as one trace a copy). The copies are compiled with every L1 tensor of the decode step allocated, so their
circular buffers end below the lowest of them (the dispatcher's check at compile, asserted here once more): they
write none of the step's L1 and need no restore. The frame tables are L1 tensors the stack's programs do write over:
they are marked "per step" (the restore leaves them alone, its image never goes stale by a binding) and written
again before the first decode pass after a prefill pass.
"""

from __future__ import annotations

import os
import time

from loguru import logger

import ttnn
from models.experimental.hy4_preview.fused.common import tracing
from models.experimental.hy4_preview.fused.kv_store import device as kv_device
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.model import reserve as RS
from models.experimental.hy4_preview.fused.model import work_area as WA
from models.experimental.hy4_preview.fused.model.decode_model import MESH, DecodeModel
from models.experimental.hy4_preview.fused.model.program import ROWS, is_mock, worker_l1_size
from models.experimental.hy4_preview.tt import prefill_bridge as pb

TRACE_REGION = 256 << 20  # the stack's trace (145 MB at 78 layers) and the decode step's
# With a second (short) stack beside the long one: its trace is the programs once more (goal50/short/NOTES.md 1:
# about 131 MB at 78 layers beside the 146 MB of every capture of today)
TRACE_REGION_TWO = 320 << 20
# With the stack's fused programs (HY4_PF_FUSE with ihc and coef; goal50/pf/NOTES.md 17) a stack's trace is about a
# third of that (measured at 78 layers, g50pf_grid78_two1024_ihc+coef_tout+skip+xg: 51 MB the long stack's, 46 MB the
# 1,024-row one's, 4 MB the decode side's captures): 64 MB a stack and 16 MB. What a stack's capture takes is not
# known before it; a LATER stack's is held against the first one's at the build (``_trace_room``).
TRACE_STACK_FUSED = 64 << 20
TRACE_REST = 16 << 20
TRACE_DECODE_MB = 8  # what the build's check keeps for the decode side's captures (4 MB measured)
# ... with the DFly2 drafter on the device (attach_drafter, R4; WP8): five decode captures (section, step, verify4,
# verify2 at the warm-up; verify2_nostate on demand, time_pass(state=False)). NOT MEASURED (the mock captures
# nothing): three verify forms of about the plain step's 4 MB each, the section (D-in, five draft layers, Z) and the
# step about 2 MB more. Set it from the first board build's "trace region with every capture" line (HY4_PDM ...)
# less the stack's captures, plus 4 MB for verify2_nostate (captured only by time_pass).
TRACE_DECODE_R4_MB = 20
LATENT_SCALE = 1.0430  # (fused/README.md "Accuracy": the stack's truncating pack; a checkpoint's: ck.latent_scale)
# The decode model's append for each way the prefill stack's pack rounds the FP8 latent (append, latent_scale): a
# stored row does not say how it was rounded, so the rows a prompt brings and the rows decode appends must be
# rounded alike. "truncate": the pack cuts the mantissa (per_token_cast_to_fp8 as it is on this base), decode
# appends the same way and one scalar in the weights answers the bias; "nearest": the pack rounds to nearest, ties
# away from zero (the stack's cache then says so: MlaKvCache.fp8_rounding), which is decode's own append
# (HY4A_FP8_NEAREST), and no scalar.
APPEND_FORMS = {"truncate": ("truncate", LATENT_SCALE), "nearest": ("nearest", None)}
# DRAM a chip the decode side takes at a depth, measured (the range is asked for with some room): 6 layers 2,420 MB,
# 78 layers 15,710 MB
RESERVE_GB = {6: 3.0, 78: 16.5}  # (78 layers: 15,709 MB with experts tp32, 16,002 MB with tp8g4)
# The range sized from what the decode side USES (experts tp8g4), MiB a chip: what it takes with every MoE layer
# shared, plus a layer's two expert streams for every MoE layer that is not, plus headroom. Measured: 3,138 MiB with
# 77 shared layers (g50e_engine_L78), 8,484 MiB with 45 (g50_ax2: 3,138 + 32 x 167.06), 16,002 MiB with none. The
# default rule (16.5 GiB less 167 MiB a shared layer) leaves 897 MiB of the range unused: 63 pool frames. Asked for
# with reserve_gb="use" (the one run with it, g50e_serve_r2, ended in a device timeout whose cause is not known).
RESERVE_USED_MB = {78: (3138, 167.06)}
RESERVE_HEADROOM_MB = 192
# DRAM a chip one prefill pass works in, outside the range (the trace's own tensors: its capture needs them free, and
# every replay writes them, so nothing else may ever live there). Measured at 78 layers, tp32: a capture with 1,018 MB
# free passed, one with 845 MB ran out in the middle of the capture, after which the mesh could not be closed.
PREFILL_WORK_MB = {6: 256, 78: 960}
# With layers whose experts the stack reads sliced from the shared tensors: the sliced path's work tensors are larger
# (at first by arithmetic from the shapes of a dispatch buffer of 4 x the tokens: 226 MB, the op's output and its
# untilized copy). It is NOT raised for the buffer of 8 x the tokens the sliced layers have by default (427 MB): the
# long stack's capture took 674 MB a chip at its worst at 78 layers with EITHER buffer (its peak is not in the sliced
# layers; logs g50c1m2_eng78_1m at 4 x, g50c1m2_rev1c8_eng78_1m and g50pf_rev1c8_rows78 at 8 x) against the 960 +
# 400 = 1,360 MB assumed here, and the 1,024-row stack's 192 MB instead of 171.
SHARED_WORK_MB = 400
# DRAM a chip a shared layer's two tensors take outside the decode range (gate | up 116,785,536 B + down 58,392,576 B;
# rounded down: the range is the decode side's without them)
SHARED_MB = 167
# pool_frames="auto": DRAM a chip left free beyond the pass's work area (the stack's per-pass input tensors and whatever
# the allocator cannot use)
POOL_MARGIN_MB = {6: 64, 78: 128}


# The draft form (draft_steps=): DRAM a chip it adds inside the decode range. The block input's token table (vocab x
# 6,144 BF16: 1,409 MiB, a replicated mesh tensor of which only the root's copy is read), the MTP layer's expert
# streams (as any MoE layer's: 167 MiB) and projection streams, the block input's hidden half, the pages of the fill
# and the steps (measured: 1,613 MiB). The pool's latent frames get one more layer slot (the MTP layer's cache).
DRAFT_MB = 1700
# drafter= (the DFly2 draft section, fused/dfly2 section.py): DRAM a chip its tensors add inside the decode range (the
# five draft layers' attention streams and dense FFN streams, the BLOCK page, z, the drop counter's page): measured
# on the mock, Drafter.dram_added (HY4_DF5 lines): 70 MiB for 3 draft layers (6-layer backbone), so about 117 MiB for
# five; asked for with some room. WP6: D-in's fusion table T' (46 MiB a chip, sharded by token id) and its constants,
# attached behind the build (Drafter.attach_in, inside PrefillDecodeModel.on_decode_built so that it lies in this
# range; not in Drafter.dram_added): 117 + 46 = 163 MiB at five draft layers. WP7 (fused/dfly2 correction.py,
# attached in the same place): the tables TG and TU (93 MiB a chip, sharded by token id) and their constants, the
# halves G_h', U_h', D (3.8 MiB), A, B, the steps' site-table entry (3 MiB) and pages: 163 + 100 = 263 MiB; a BFP8
# step head (Correction(head="bfp8")) 25 MiB more: 288 MiB. Asked for with some room.
DRAFTER_MB = 320
# shard_tables=True: the embedding table and the draft form's token table held once on the mesh, by token id (46 MB a
# chip each in place of 1,417; fused/model DecodeModel(shard_tables=True)): what the decode range then needs less,
# MiB a chip, a table
TABLE_SHARD_MB = 1370
# role="prefill": tiny reserve outside _capture_free so KvCopy plan buffers (~12 KB) allocate cleanly after the
# prefill stack's capture without intersecting its capture work area.
PREFILL_ONLY_RESERVE_MB = 1
MTP_TABLE_DIR = os.environ.get("HY4_MTP_TABLE_DIR", "generated/hy4_preview/weights/mtp")


KV_FP8_ROUNDING_ENV = "HY4_KV_FP8_ROUNDING"


def _configured_fp8_rounding() -> str:
    """Resolve the FP8 KVPE rounding mode from ``HY4_KV_FP8_ROUNDING`` (default ``"truncate"``).

    Matches ``Hy4Adapter.kvpe_fp8_rounding`` so a decode-only build (which builds no
    prefill stack) selects the same ``(append, latent_scale)`` as a prefill server
    launched with the same environment.
    """
    value = os.environ.get(KV_FP8_ROUNDING_ENV, "").strip().lower() or "truncate"
    if value not in APPEND_FORMS:
        raise ValueError(f"{KV_FP8_ROUNDING_ENV}={value!r}: expected one of {sorted(APPEND_FORMS)}")
    return value


def append_form(kvpe_caches, ck=None, rounding=None) -> tuple:
    """(append, latent_scale) of a decode model that appends to the caches the prefill stacks write (APPEND_FORMS),
    from the rounding each stack's KVPE cache declares (``fp8_rounding``: "truncate" / "nearest", or an enum with
    that value; a cache that declares none truncates: the pack before it had the choice). When no stack was built
    (``role="decode"``), ``rounding`` (if given) or ``HY4_KV_FP8_ROUNDING`` selects the form, refusing contradictions
    between explicit ``rounding`` and ``HY4_KV_FP8_ROUNDING``. Refuses stacks that round differently and a rounding
    this model has no append for, at the build: a mismatch would be read as plausible rows about 4 % off, not as a
    failure. The truncating form's scalar is the checkpoint's (``ck.latent_scale``), LATENT_SCALE without one."""
    said = []
    for cache in kvpe_caches:
        r = getattr(cache, "fp8_rounding", None)
        said.append("truncate" if r is None else str(getattr(r, "value", r)))
    if rounding is not None:
        said.append(str(getattr(rounding, "value", rounding)))
    if not kvpe_caches:
        env_set = bool(os.environ.get(KV_FP8_ROUNDING_ENV, "").strip())
        if rounding is None or env_set:
            said.append(_configured_fp8_rounding())
    names = sorted(set(said)) or ["truncate"]
    assert len(names) == 1, f"the prefill stacks' KVPE caches round the FP8 latent differently: {said}"
    assert (
        names[0] in APPEND_FORMS
    ), f"the prefill stack's KVPE cache rounds the FP8 latent {names[0]!r}; the decode model appends {sorted(APPEND_FORMS)}"
    append, scale = APPEND_FORMS[names[0]]
    if scale is not None and ck is not None:
        scale = ck.latent_scale
    return append, scale


def _ints(value) -> list:
    """None / 0 -> []; an int, a list or "1024,2048" -> the ints."""
    if value is None or value == "" or value == 0:
        return []
    if isinstance(value, str):
        return [int(v) for v in value.split(",") if v and int(v)]
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def trace_region(mesh_device) -> str:
    """The trace region's use, MB a chip: "used of size" (every captured trace lives there; a capture that does not
    fit ends in a fatal error at its end)."""
    try:
        v = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
        return (
            f"{v.total_bytes_allocated_per_bank * v.num_banks >> 20} of {v.total_bytes_per_bank * v.num_banks >> 20} MB"
        )
    except Exception as error:  # (a measurement: never the reason a build fails)
        return f"not known ({error})"


def trace_region_mb(mesh_device) -> tuple:
    """(used, size) of the trace region, MB a chip; None when the device does not say."""
    try:
        v = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
        return (v.total_bytes_allocated_per_bank * v.num_banks >> 20, v.total_bytes_per_bank * v.num_banks >> 20)
    except Exception:
        return None


def prefill_latent_eps() -> float:
    """The eps of the prefill stack's latent norms (q_a_layernorm, kv_a_layernorm) on this process's checkpoint, as
    the stack derives it: models/demos/deepseek_v3_d_p reference/hy4_config.py checkpoint_values on the checkpoint's
    config.json (what the stack's config carries as mla_low_rank_norm_eps and tt/mla/mla.py ttMLA.low_rank_norm_eps
    reads). Without a checkpoint (HY4_HF_MODEL unset): the stack's constant Hy4Config.LOW_RANK_NORM_EPS."""
    from models.demos.deepseek_v3_d_p.reference.hy4_config import (
        Hy4Config,
        checkpoint_values,
        load_hy4_config_json,
    )
    from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

    ck = checkpoint_or_none()
    if ck is None:
        return float(Hy4Config.LOW_RANK_NORM_EPS)
    return float(checkpoint_values(load_hy4_config_json(ck.root)).low_rank_norm_eps)


def stack_eps_differs() -> str | None:
    """Why no PrefillDecodeModel can be built on this process's checkpoint, or None when one can: the prefill
    stack's latent eps (prefill_latent_eps, the stack's derivation) is not the checkpoint's (checkpoint.py's). The two
    derivations agree on both checkpoints, so this is None unless one of them is wrong. A test that builds one SKIPS
    on that reason instead of failing on the constructor's assert. No checkpoint (HY4_HF_MODEL unset): None (the
    constructor then raises, naming the variable)."""
    from models.experimental.hy4_preview.checkpoint import checkpoint_or_none

    ck = checkpoint_or_none()
    if ck is None or float(ck.latent_eps) == prefill_latent_eps():
        return None
    return (
        f"the prefill stack's latent eps {prefill_latent_eps()} is not {ck.name}'s {ck.latent_eps}: no "
        f"PrefillDecodeModel on this checkpoint (the stack's derivation and checkpoint.py's disagree)"
    )


def refuse_draft_form(ck, draft_steps=None, prompt_entries=None) -> None:
    """The MTP draft form (draft_steps, prompt_entries=True) refused on a checkpoint without an MTP layer
    (tencent/Hy4; hy4_backbone_decode_spec.md 3.3): the constructor's check, and open()'s before the mesh."""
    from models.experimental.hy4_preview.fused.model.decode_model import require_mtp

    if draft_steps is not None:
        require_mtp(ck, f"PrefillDecodeModel(draft_steps={draft_steps})")
    if prompt_entries:
        require_mtp(ck, "PrefillDecodeModel(prompt_entries=True)")


def serving_latent_eps(ck, latent_eps=None) -> float:
    """The decode model's latent eps in a serving model (None: the checkpoint's), which must equal the prefill
    stack's (spec 4.3: AssertionError) and the checkpoint's (a foreign eps serves nothing: CheckpointError); the
    constructor's check, and open()'s before the mesh."""
    from models.experimental.hy4_preview.fused.model.decode_model import resolve_latent_eps

    eps, foreign = resolve_latent_eps(latent_eps, ck)
    stack = prefill_latent_eps()
    assert eps == stack, (
        f"the decode model's latent eps {eps} is not the prefill stack's {stack} "
        f"(spec 4.3): a conversation's rows would mix two norms"
    )
    if foreign:
        from models.experimental.hy4_preview.checkpoint import CheckpointError

        raise CheckpointError(
            f"PrefillDecodeModel(latent_eps={latent_eps}): {ck.name}'s latent norms run at {ck.latent_eps}; a "
            f"serving model takes the checkpoint's eps only (a foreign eps is a bare DecodeModel's, for tests)"
        )
    return eps


def trace_region_bytes(stacks: int, fused: bool = None) -> int:
    """Bytes of trace region for a model with ``stacks`` prefill stacks: TRACE_REGION / TRACE_REGION_TWO as the
    stack builds by default; with the fused programs (None: by HY4_PF_FUSE) TRACE_STACK_FUSED a stack and TRACE_REST.
    Three stacks: the fused programs only (three traces of the default programs are 440 MB a chip)."""
    if fused is None:
        fused = {"ihc", "coef"} <= set(os.environ.get("HY4_PF_FUSE", "").split(","))
    if fused and stacks > 1:  # (one stack: the region as it has been, the forms that passed with it)
        return stacks * TRACE_STACK_FUSED + TRACE_REST
    assert stacks <= 2, f"{stacks} prefill stacks: with the fused programs only (HY4_PF_FUSE=ihc,coef)"
    return TRACE_REGION_TWO if stacks == 2 else TRACE_REGION


class PrefillDecodeModel:
    rows: int = ROWS
    supports_rewind: bool = True
    supports_prefill: bool = True
    prefill_chunk: int = pb.CHUNK  # the most tokens one prefill pass writes
    prefill_grid: int = pb.CHUNK  # a prefill pass starts at a multiple of this
    on_stack_built = None  # tests: called as on_stack_built(model, index) right after a prefill stack's build
    # tests (the DFly2 drafter's state, fused/dfly2 state.py DraftState): called as on_decode_built(model) right after
    # the decode model's build, inside its DRAM range and before the warm-up, the restore's image and the step's
    # capture: what it allocates lies in the decode side's range, its host writes into L1 are in the restore, and
    # the layer programs it changes (LayerState.snap) are in the captured step
    on_decode_built = None

    def __init__(
        self,
        mesh_device,
        layers=78,
        max_positions=65_536,
        keep_logits=False,
        prefill_layout="tp32",
        reserve_gb=None,
        mlp_split="tp8g4",
        check_every=64,
        stores=None,
        shared_layers=(),
        pool_frames=None,
        work_mb=None,
        draft_steps=None,
        prompt_entries=None,
        shard_tables=False,
        zero_pool=True,
        prefill_grid=None,
        prefill_overlap=None,
        prefill_short=None,
        prefill_long=True,
        short_caches="shared",
        short_scratch="own",
        short_work_mb=None,
        key_slots=None,
        dfly=False,
        latent_eps=None,
        drafter=None,
        attach_drafter=None,
        role="both",
        fp8_rounding=None,
    ):
        """pool_frames: None: every row's conversation in place in the stack's caches (8 rows of max_positions).
        A number or "auto": the workbench + pool form (the module docstring): the stack's caches are one slot of
        max_positions positions, the pool has that many frames of 8,192 positions ("auto": what the DRAM has free
        beside the stack, the decode range and a pass's work area; at most 8 x max_positions / 8,192: the key store's
        frames), and max_positions is the longest conversation (the scan's stripe rows).
        work_mb: the DRAM a chip that must be free for the stack's capture (default: PREFILL_WORK_MB of the depth,
        plus SHARED_WORK_MB with shared layers); what pool_frames="auto" leaves beside the pool, plus its margin.
        shared_layers: MoE layers whose routed experts exist ONCE (fused/moe/shared.py SharedLayers): their gate | up
        and down tensors (fused/moe/prepare.py format 2, under HY4_SHARED_STREAMS) are loaded first, the stack reads
        them through per-expert views (its MoE of that layer runs sliced: tt/hy4/shared_experts.py; it loads no
        expert weights of its own for the layer) and the decode model streams the same two tensors. Every MoE layer
        of the decode side is then in the shared order (expert_order="shared"); experts tp8g4 only.
        draft_steps: None: no drafts. 0, 1 or 2: the DRAFT FORM (the workbench + pool form only): the decode model
        with the MTP layer and the block input on the device (DecodeModel(mtp=True), fused/mtp block_input.py), the fill and
        that many draft steps in the pass's trace: ``decode_blocks`` runs verify blocks of up to ``max_block`` = 2 +
        draft_steps rows. The pool's latent frames then have one more layer slot (the layer's cache) and the decode
        range is DRAFT_MB larger.
        prompt_entries (off by default; None: HY4_PROMPT_ENTRIES=1 turns it on; the draft form only): the prefill
        stack runs its own MTP level behind the trunk (tt/prefill_bridge.py PrefillBridge(mtp_levels=1)): the
        workbench's caches have one more layer slot (the MTP layer's entry of every prompt position) and one more
        index slot; the copies carry the layer slot into the pool's (it has it with the draft form), and a
        conversation's drafter then reads its layer's entries from position 0 (draft_start 0) instead of from the
        request's first decode position. goal50/draft/PROMPT_ENTRIES.md.
        shard_tables: the decode model's embedding table (and, with drafts, the draft form's token table) sharded by
        token id (DecodeModel(shard_tables=True)); the default decode range is then TABLE_SHARD_MB smaller a table,
        which pool_frames="auto" turns into pool frames (or the caller into fewer shared layers).
        zero_pool: the pool's two tensors are zeroed by the chips when they are allocated, so that every frame holds
        finite rows before a row can be bound to it (a decode pass reads rows above a conversation's top and masks
        them: a frame of raw DRAM gives wrong tokens from its first position on). False only in the test of that
        fault (serve/tests/test_board_engine.py stage "fresh").
        prefill_grid: None: a prefill pass starts at a multiple of 4,096 (the stripe period). A divisor of 4,096 that is
        a multiple of 32: a pass may start at any multiple of it (the stack writes a chunk from any 32-row tile: its
        input is rotated over the chips, tt/hy4/kv_cache.py KvStripe.check_resume), so a conversation that goes on
        re-does at most that many tokens less one instead of up to 4,095. A pass is still at most 4,096 tokens.
        512 (the SP chip's slab of the chunk) leaves every cache row equal in every bit to passes on the period
        (tests/test_prefill_fine_grid.py, serve/tests/test_board_engine.py stage grid). A grid below 512 does not: a
        row is then reduced on another chip of its SP row than on the period, the FP8 / BFP8 packs round other
        steps, and the rows differ by a quantisation step from layer 0 on (the tokens were equal where it was run).
        prefill_overlap: None: the stack as it builds by default (its MoE layers with whole experts load a two-sub-device
        manager around dispatch: the captured pass is two more segments a layer, with host switches between them).
        False: built without (tt/prefill_bridge.py PrefillBridge(overlap_dispatch=False)): fewer segments, ONE when no
        layer has whole experts or all are shared.
        prefill_short (off by default: None; 1024 | 2048; or both, [1024, 2048] / "1024,2048": a THIRD stack, each
        built and captured as described here, the fewest rows first; shared caches only; with HY4_SHORT_TWICE a pass
        of 1,025 .. 2,048 tokens is then ONE run of the 2,048-row stack): a SECOND prefill stack built for passes of that many rows
        (tt/prefill_bridge.py PrefillBridge(chunk=, cache_chunk=4096): it reads and writes the caches in the long
        stack's 128-token stripe, goal50/sp/NOTES.md). A pass of at most that many tokens then runs on the short
        stack, every other pass on the long one (``prefill`` / ``prefill_bench`` choose by end - start). The short
        stack shares the long one's weights (WeightMemo, the routed experts too) and, with short_caches="shared", its
        two cache tensors; it has a TT_CCL of its own; BOTH stacks are built before the ballast and the pool, and
        each capture has a DRAM work area of its own (the short capture's range is held by a ballast during the long
        capture, and every other free block is plugged during the short one). The trace region must hold every
        stack's trace (open(): trace_region_bytes(); a later capture that would not fit is refused at the build).
        prefill_long=False (tests): the short stack ALONE: no long stack is built, every pass is at most
        prefill_short tokens (``prefill_chunk``).
        short_caches="own" (the ladder's rungs R1 / R2 only): the short stack allocates two cache tensors of its own
        and NO pass is routed to it: a test drives ``stacks[1]`` itself.
        short_scratch="shared" (off by default: "own"; HY4_SHORT_SCRATCH): the short stack's TT_CCL uses the long
        stack's two cache-sized scratch buffers (PrefillBridge(share_scratch=True)): 840 B a position a chip less.
        short_work_mb (None: the long stack's ``work_mb``; HY4_SHORT_WORK_MB): the DRAM a chip of the short stack's
        capture work range; what the short capture needs at a depth is to be measured (its build logs the peak).
        With two short stacks: one value is the 1,024-row stack's and the 2,048-row one's is twice it, or "350,700".
        key_slots (the workbench + pool form; None: HY4_KEY_SLOTS, unset or "" = "auto", the default since
        2026-12-02: one conversation of 1,048,576 positions is served with it). "off": the
        pool's index-key store is 8 slots of max_positions (Stack.set_indexer's shape: 8 x max_positions / 8,192 key
        frames whatever the pool has). "auto": K slots of max_positions, K the fewest that hold the pool
        (kv_store/frames.py key_slots_for; with pool_frames="auto" the pool and K are solved together, pool_for: the
        keys' bytes come out of the pool's room); "frame": frame-major index-key pool of ``pool_frames`` frames
        (``[pool_frames * full_layers, 1, 256, 128]``, ``cap == 1``, required for direct-DRAM NIXL transfer with
        packed per-frame descriptors); a number: that many slots (1 .. 8; the pool at most its frames).
        The decode side's programs are the same (the key tensor's shape and address aside): its rows read and
        append keys through their frame tables only (DecodeModel: a key store of fewer slots).
        max_positions: positions a row holds (frames of 8,192); the stack's caches are allocated for 8 rows of it
        (1,805 B a position a chip over the 78 + 21 layer slots). reserve_gb: the DRAM range of the decode side, per
        chip (default by depth; "use": what the decode side uses plus RESERVE_HEADROOM_MB). stores: only on the mock, where no stack is built: two tensors of the stack's
        layout (tests).
        dfly (the workbench + pool form; not with draft_steps): the decode model in the DFly2 backbone form
        (DecodeModel(dfly=True): no MTP layer, so the pool's frames have the workbench's 78 latent slots and the
        decode range no DRAFT_MB; verify blocks of up to 7 rows through ``decode_blocks``, the walk in the DFly2 form).
        latent_eps: the decode model's latent norms' eps (DecodeModel(latent_eps=); None: the checkpoint's, the
        preview's 1e-6 or tencent/Hy4's 1e-5). It must equal the prefill stack's (prefill_latent_eps(), derived from
        the checkpoint's config.json by the stack's checkpoint_values; spec 4.3) and the checkpoint's (a foreign eps
        is refused: CheckpointError): both asserted at the start, and the built stacks' own eps after the build.
        draft_steps, prompt_entries: the MTP draft form; refused on a checkpoint without an MTP layer (tencent/Hy4).
        drafter (dfly only): the DFly2 draft section in the decode model (DecodeModel(drafter=); fused/dfly2
        section.py); its draft layers' eps is the drafter's own, not checked against the stack's (spec 4.3). The
        decode range is then DRAFTER_MB larger (with reserve_gb None or "use").
        attach_drafter (with drafter; WP8): "bf16" | "bfp8": the whole drafter on the device in the serving form,
        attached inside the decode range before the warm-up (Drafter.attach_serving: the drafter's state, D-in, the
        correction with that step head, the pass as the traces of spec 3.4 R4); needs the walk (HY4_DM_WALK=1).
        The warm-up then compiles and captures the four traces (section, step, verify4, verify2). None: as before
        (a test attaches what it needs through on_decode_built).
        role: "both" (default): prefill stack(s) + decode model. "prefill": prefill stack(s) + pool + KvCopy only (no
        decode model; requires pool_frames= and refuses draft_steps, dfly, drafter, attach_drafter). "decode": decode
        model + pool only (no prefill stack or workbench; requires pool_frames= and refuses MTP draft_steps /
        prompt_entries so frame geometry matches role="prefill").
        fp8_rounding: None (default) or "truncate" / "nearest" (or enum with that value). Selects the decode append
        form when no prefill stack is built (role="decode", defaulting to HY4_KV_FP8_ROUNDING or "truncate"), and is
        checked for agreement with built stacks and HY4_KV_FP8_ROUNDING on every role."""
        assert drafter is None or dfly, "a draft section: dfly=True"
        t0 = time.perf_counter()
        if prefill_grid is not None:  # (the class default: the stripe period)
            grid = int(prefill_grid)
            assert (
                grid >= 32 and grid % 32 == 0 and pb.CHUNK % grid == 0
            ), f"prefill_grid {grid}: a divisor of 4,096 on the 32-row tile"
            self.prefill_grid = grid
        self.mesh, self.layers = mesh_device, int(layers)
        self.bridge = self.reserve = self.pf = self.restore = self.restore_trace = self.dm = None
        # The stacks, the long one first: [{"rows", "bridge", "pf"}]. ``bridge`` / ``pf`` are the first one's (the
        # workbench's caches are its caches).
        self.stacks, self.work_reserves, self.l1_reserve, self.l1_reserves = [], [], None, []
        # (tests and the ladder's jobs name the switch by the environment: HY4_PREFILL_SHORT=1024 | 2048, or BOTH
        # short stacks, "1024,2048"; HY4_PREFILL_LONG=0, HY4_SHORT_CACHES=own; an argument given wins; unset = off)
        if prefill_short is None:
            prefill_short = _ints(os.environ.get("HY4_PREFILL_SHORT", "")) or None
            if prefill_short is not None:
                prefill_long = os.environ.get("HY4_PREFILL_LONG", "1") != "0"
                short_caches = os.environ.get("HY4_SHORT_CACHES", short_caches)
                short_scratch = os.environ.get("HY4_SHORT_SCRATCH", short_scratch)
                if short_work_mb is None and os.environ.get("HY4_SHORT_WORK_MB"):
                    short_work_mb = os.environ["HY4_SHORT_WORK_MB"]
        # The short stacks, the fewest rows first; ``prefill_short`` stays the first one's rows (None: none).
        self.prefill_shorts = sorted(_ints(prefill_short))
        self.prefill_short = self.prefill_shorts[0] if self.prefill_shorts else None
        assert len(set(self.prefill_shorts)) == len(self.prefill_shorts) <= 2, f"prefill_short {prefill_short}"
        # (4,096 with caches of its own: the ladder's rung R1, a second stack of the long one's geometry)
        assert all(r in (1024, 2048) for r in self.prefill_shorts) or (
            self.prefill_shorts == [pb.CHUNK] and prefill_long and short_caches == "own"
        ), f"prefill_short {prefill_short}: 1,024 or 2,048 rows (or both)"
        assert (
            prefill_long or len(self.prefill_shorts) == 1
        ), "prefill_long=False: ONE short stack alone (prefill_short=)"
        assert short_caches in ("shared", "own") and short_scratch in ("shared", "own"), (short_caches, short_scratch)
        assert len(self.prefill_shorts) < 2 or short_caches == "shared", "two short stacks: on the long stack's caches"
        self.short_routed = self.prefill_short is not None and (short_caches == "shared" or not prefill_long)
        stack_rows = ([pb.CHUNK] if prefill_long else []) + self.prefill_shorts
        # A later stack's capture work range, MB a chip: the long stack's work_mb by default; one value given
        # (short_work_mb / HY4_SHORT_WORK_MB) is the FIRST short stack's and grows with the rows for the next
        # (350 at 1,024 rows -> 700 at 2,048); or one value a short stack, "350,700".
        work_given = _ints(short_work_mb)
        assert len(work_given) in (0, 1, len(self.prefill_shorts)), (short_work_mb, self.prefill_shorts)
        if len(work_given) == 1 and len(self.prefill_shorts) > 1:
            work_given = [work_given[0] * r // self.prefill_shorts[0] for r in self.prefill_shorts]
        self.prefill_chunk = max(stack_rows)  # (the class default with the long stack; the short one's alone)
        if prefill_grid is None and self.prefill_grid > self.prefill_chunk:  # (the short stack alone: its own rows)
            self.prefill_grid = self.prefill_chunk
        assert (
            self.prefill_grid <= self.prefill_chunk and self.prefill_chunk % self.prefill_grid == 0
        ), f"prefill_grid {self.prefill_grid} with passes of at most {self.prefill_chunk} tokens"
        self.passes, self.prefill_s, self.restore_s = 0, 0.0, 0.0
        # HY4_SHORT_TWICE=1 (off by default): a pass of more tokens than the routed short stack's rows R and at most
        # 2 R runs the SHORT stack twice, [start, start + R) then [start + R, end), in place of one run of the long
        # stack (_pass_runs). It stays ONE pass to the caller (one restore behind it, one count of the policy's
        # consecutive prefill passes); its rows are the short stack's (not bit-equal to the long stack's, as every
        # short pass's).
        self.short_twice = os.environ.get("HY4_SHORT_TWICE", "0") == "1"
        self.twice = 0  # (passes that ran as two short runs)
        self.pooled = pool_frames is not None
        self.role = str(role)
        assert self.role in ("both", "prefill", "decode"), f"role {role!r}: 'both', 'prefill', or 'decode'"
        if self.role != "both":
            assert self.pooled, f"PrefillDecodeModel(role={self.role!r}) requires pool_frames="
        if self.role == "prefill":
            assert (
                draft_steps is None and not dfly and drafter is None and attach_drafter is None
            ), "PrefillDecodeModel(role='prefill') builds no decode model (no draft_steps, dfly, or drafter)"
        if self.role == "decode":
            assert draft_steps is None and not prompt_entries, (
                "PrefillDecodeModel(role='decode') refuses MTP draft_steps / prompt_entries: "
                "role='prefill' builds no MTP slot, so pool frame geometry and prompt entries would not match"
            )
        from models.experimental.hy4_preview.checkpoint import checkpoint
        from models.experimental.hy4_preview.fused.model.decode_model import resolve_latent_eps

        # the checkpoint ($HY4_HF_MODEL) decides the MTP layer and the latent eps (hy4_backbone_decode_spec.md 3.3)
        self.checkpoint = ck = checkpoint()
        refuse_draft_form(ck, draft_steps, prompt_entries)
        self.draft_steps = None if draft_steps is None else int(draft_steps)
        assert self.draft_steps is None or (
            self.pooled and 0 <= self.draft_steps <= 2
        ), "the draft form: the pool, 0 .. 2 steps"
        if prompt_entries is None:
            prompt_entries = os.environ.get("HY4_PROMPT_ENTRIES", "0") == "1" and self.draft_steps is not None
        self.prompt_entries = bool(prompt_entries)
        assert not self.prompt_entries or self.draft_steps is not None, "prompt_entries: the draft form (draft_steps=)"
        self.dfly = bool(dfly)
        assert not self.dfly or (self.pooled and self.draft_steps is None), "dfly: the pool, no MTP draft form"
        # spec 4.3: the decode side's latent norms and the prefill stack's must use the same eps, or the rows of one
        # conversation mix two norms. The stack's is its config's, derived from the checkpoint's config.json
        # (models/demos/deepseek_v3_d_p reference/hy4_config checkpoint_values); no override. The decode side's is
        # the checkpoint's (None) and nothing else: a foreign eps serves nothing (hy4_backbone_decode_spec.md 3.3).
        self.latent_eps, _ = resolve_latent_eps(latent_eps, ck)
        self.stack_latent_eps = prefill_latent_eps()
        logger.info(
            f"HY4_PDM latent norms' eps: the decode model's backbone {self.latent_eps} ({ck.name}'s "
            f"{ck.latent_eps}), the prefill stack's {self.stack_latent_eps}"
        )
        serving_latent_eps(ck, latent_eps)  # (the stack's first, spec 4.3; then a foreign eps is refused)
        self.bench = self.pool = self.copies = None
        self.pool_frames = self.bench_frames = 0
        if key_slots is None:
            key_slots = os.environ.get("HY4_KEY_SLOTS", "") or "auto"
        if key_slots == "off" or not self.pooled:
            key_slots = None  # ("off": 8 slots of max_positions; in place there is no pool: the stack's caches, 8 rows)
        self.key_slots = key_slots if key_slots in (None, "auto", "frame") else int(key_slots)
        assert (
            self.key_slots in (None, "auto", "frame") or 1 <= self.key_slots <= ROWS
        ), f"key_slots {key_slots}: frame, auto, off, or 1 .. {ROWS}"
        self._tables_stale = False
        self.copy_s, self.copy_frames, self.table_s, self.table_writes = 0.0, 0, 0.0, 0
        self.capture_free_mb = self.capture_peak_mb = None
        self.capture_books = self.work_area_built = None
        self._work_area_at_close = False
        self.shared_layers = sorted(int(n) for n in shared_layers)
        self.shared = None  # moe/shared.py SharedLayers: the shared layers' gate | up and down tensors
        assert all(0 < n < self.layers for n in self.shared_layers), (self.shared_layers, self.layers)
        assert not self.shared_layers or mlp_split == "tp8g4", "shared experts are the 8-chip-group layout's"
        if reserve_gb == "use":  # (the range from what the decode side uses: RESERVE_USED_MB)
            assert self.layers in RESERVE_USED_MB and mlp_split == "tp8g4", (self.layers, mlp_split)
            base, a_layer = RESERVE_USED_MB[self.layers]
            own = self.layers - 1 - len(self.shared_layers)  # (MoE layers whose streams the decode side holds itself)
            reserve = int(base + own * a_layer + RESERVE_HEADROOM_MB) << 20
        else:
            reserve = int(
                float(reserve_gb if reserve_gb is not None else RESERVE_GB.get(self.layers, 16.5)) * (1 << 30)
            )
            if reserve_gb is None:  # (the shared layers' two streams are not allocated inside the range)
                reserve -= len(self.shared_layers) * SHARED_MB << 20
        self.shard_tables = bool(shard_tables)
        self.zero_pool, self.zero_pool_s = bool(zero_pool), None
        if self.shard_tables and reserve_gb is None:
            reserve -= (1 + (self.draft_steps is not None)) * TABLE_SHARD_MB << 20
        if self.draft_steps is not None and (reserve_gb is None or reserve_gb == "use"):
            reserve += DRAFT_MB << 20
            if reserve_gb == "use":  # (the base was measured before the pass's inputs were held on the device: the
                reserve += 128 * int(max_positions)  # RoPE table, 128 B a position; the default range has the room)
        if drafter is not None and (reserve_gb is None or reserve_gb == "use"):
            reserve += DRAFTER_MB << 20
        banks = RS.dram_view(mesh_device)["banks"]
        has_prefill = self.role != "decode"
        has_decode = self.role != "prefill"
        try:
            if has_prefill:
                if is_mock():
                    assert stores is not None, "the mock builds no prefill stack: stores=(latent rows, index keys)"
                else:
                    from models.experimental.hy4_preview.fused.kv_store.engine import StackPrefill

                    self._load_shared()
                    # Every stack is built here, before the ballast, the pool and any capture: whatever a stack holds for
                    # its lifetime (weights, buffers, tables, its TT_CCL's semaphores) is allocated before any trace's
                    # temporaries exist. A second stack: the first one's weights (memo), a TT_CCL of its own.
                    memo = pb.WeightMemo() if len(stack_rows) > 1 else None
                    # (a later stack's main L1: held while the first stack's programs are compiled; reserve.L1Reserve)
                    # One range a later stack, each held until ITS stack is built: with three stacks the second one's
                    # programs are compiled while the third one's range is still held, so they end below it too (a
                    # range shared by both would let the second stack's programs lie over the third one's buffers).
                    # The LAST stack's range is allocated first (L1 is taken from the top): the second stack's then
                    # borders the free L1 below it, as with two stacks.
                    self.l1_reserves = [RS.L1Reserve(mesh_device) for _ in stack_rows[1:]][::-1]
                    self.l1_reserve = self.l1_reserves[0] if self.l1_reserves else None
                    for i, rows in enumerate(stack_rows):
                        if i > 0:
                            self.l1_reserve = self.l1_reserves[i - 1]
                            self.l1_reserve.open()
                        d0 = pb.dram(mesh_device)
                        bridge = pb.PrefillBridge(
                            mesh_device,
                            num_layers=self.layers,
                            num_users=1 if self.pooled else ROWS,
                            max_seq_len=int(max_positions),
                            use_trace=True,
                            layout=prefill_layout,
                            **({"mtp_levels": 1} if self.prompt_entries else {}),
                            overlap_dispatch=prefill_overlap,
                            **({} if rows == pb.CHUNK else {"chunk": rows, "cache_chunk": pb.CHUNK}),
                            **({} if memo is None else {"memo": memo}),
                            **({} if i == 0 else {"own_ccl": True, "share_scratch": short_scratch == "shared"}),
                            **({"caches_from": self.stacks[0]["bridge"]} if i > 0 and short_caches == "shared" else {}),
                        )
                        self.stacks.append({"rows": rows, "bridge": bridge, "pf": None})
                        l1_before = set(RS.buffers(mesh_device, "L1"))
                        bridge.build()
                        if i > 0:
                            # What a later stack keeps in main L1 (its ops' own global semaphores; its TT_CCL's are in
                            # L1_SMALL) must lie in the range that was held while the first stack's programs were
                            # compiled: anywhere else a pass of the first stack can write over it.
                            kept = sorted(set(RS.buffers(mesh_device, "L1")) - l1_before)
                            outside = self.l1_reserve.outside(kept)
                            logger.info(
                                f"HY4_PDM prefill stack {i}: {len(kept)} buffers in main L1 after its build, "
                                f"{len(kept) - len(outside)} inside the range held for them ({self.l1_reserve.size} B a "
                                f"core at {self.l1_reserve.address}); outside: {outside[:8] or 'none'}"
                            )
                            assert not outside, (
                                f"prefill stack {i} keeps {len(outside)} main-L1 buffers outside the range held for them "
                                f"(a pass of the first stack can write over them): {outside[:6]}"
                            )
                        if self.on_stack_built is not None:  # (a test's look at the device between two builds)
                            self.on_stack_built(self, i)
                        d1 = pb.dram(mesh_device)
                        logger.info(
                            f"HY4_PDM prefill stack {i} ({rows} rows a pass"
                            + ("" if rows == pb.CHUNK else f", caches in the stripe of {pb.CHUNK}")
                            + f"): built, + {1e3 * (d1['allocated_gb'] - d0['allocated_gb']):.0f} MB of DRAM a chip"
                            + (
                                ""
                                if memo is None
                                else f"; weight files taken from the memo {memo.hits}, loaded {memo.misses}; routed-expert "
                                f"layers taken {memo.routed_hits}, loaded {memo.routed_misses}"
                            )
                            + f"; TTNN weight cache root (PREFILL_TTNN_CACHE) {os.environ.get('PREFILL_TTNN_CACHE')}"
                            + f"; DRAM a chip {d1}"
                        )
                    self.bridge = self.stacks[0]["bridge"]
                    # (the built stacks' own eps, ttMLA's reading of their configs: the same as the decode side's)
                    built = [s["bridge"].latent_eps for s in self.stacks]
                    assert all(
                        e == self.latent_eps for e in built
                    ), f"the built prefill stacks' latent eps {built} is not the decode model's {self.latent_eps}"
                    stores = (self.bridge.kv_caches.kvpe.storage, self.bridge.kv_caches.index)
                t_stack = time.perf_counter() - t0
            else:
                if not is_mock():
                    self._load_shared()
                stores = None
                t_stack = 0.0
            if has_decode and (has_prefill or pool_frames == "auto"):
                self.reserve = RS.DramReserve(mesh_device, reserve // banks)
            elif not has_decode and self.pooled:
                # Hold a tiny reserve outside _capture_free so KvCopy plan buffers (~12 KB) can be allocated
                # after runtime.capture_trace(caches) without intersecting the prefill stack's capture work area.
                self.reserve = RS.DramReserve(mesh_device, (PREFILL_ONLY_RESERVE_MB << 20) // banks)
            need = PREFILL_WORK_MB.get(self.layers, 960) + (SHARED_WORK_MB if self.shared_layers else 0)
            if work_mb is not None:
                need = int(work_mb)
            # (a second stack's capture works in a range of its own, as large: the pool leaves room for both)
            later = len(stack_rows) - 1 if has_prefill else 0
            need_later = ([need] * later if not work_given else list(work_given)) if has_prefill else []
            if self.pooled:
                stores = self._make_pool(
                    stores,
                    int(max_positions),
                    pool_frames,
                    (need + sum(need_later)) if has_prefill else 0,
                )
            if not has_prefill and self.reserve is not None:
                self.reserve.release()
                self.reserve = None
            self._capture_free = []
            if has_prefill:
                # A later stack's work area: a ballast holds it NOW, through the first capture (whose temporaries land
                # outside it); for its own capture every other free block is plugged and the ballast freed.
                self.work_reserves = [RS.DramReserve(mesh_device, (mb << 20) // banks) for mb in need_later]
                # Where the stacks' captures can put their tensors: the DRAM that is free NOW (the ballast and the pool
                # are allocated) and the later stacks' ranges. Every replay writes through those addresses, so nothing
                # allocated after the captures may lie there: checked below, when the decode side and the store's
                # programs exist (work_area_check).
                self._capture_free = self._free_dram() + [(w.address, w.address + w.size) for w in self.work_reserves]
                if not is_mock():
                    view = RS.dram_view(mesh_device)
                    free = view["free"] * banks >> 20
                    assert not self.pooled or view["largest"] * banks >> 20 >= need, (
                        f"the largest free DRAM block is {view['largest'] * banks >> 20} MB a chip beside the pool; a "
                        f"prefill pass works in {need} MB: fewer pool frames"
                    )
                    assert free >= need, (
                        f"{free} MB of DRAM a chip is free beside the stack ({max_positions} positions a row) and a "
                        f"{reserve >> 20} MB range; a prefill pass works in {need} MB: fewer positions or a smaller range"
                    )
                    runtime, caches = self.bridge.runtime, self.bridge.kv_caches
                    from models.experimental.hy4_preview.fused.kv_store.dram_peak import DramPeak

                    with DramPeak(mesh_device) as peak:  # (what the capture takes at its worst, sampled: a lower bound)
                        runtime.capture_trace(caches)
                        ttnn.synchronize_device(mesh_device)
                    self.capture_free_mb, self.capture_peak_mb = free, peak.mb
                    logger.info(
                        f"HY4_PDM the stack's capture ({max_positions} positions a slot, {1 if self.pooled else ROWS} slots): "
                        f"{free} MB of DRAM a chip free before it (the largest block {view['largest'] * banks >> 20} MB), its "
                        f"temporaries took at least {peak.mb} MB at their worst ({peak.samples} samples of the allocator); "
                        f"the pass's work area is assumed to be {need} MB; trace region after it: {trace_region(mesh_device)}"
                    )
                    self.pf = self.stacks[0]["pf"] = StackPrefill(runtime, caches, mesh_device, pb.MESH, trace=True)
                    trace_first = trace_region_mb(mesh_device)  # (the first stack's trace, the only one so far)
                    decode_trace_mb = (
                        0
                        if not has_decode
                        else (TRACE_DECODE_R4_MB if attach_drafter is not None else TRACE_DECODE_MB)
                    )
                    for i, (stack, work) in enumerate(zip(self.stacks[1:], self.work_reserves), start=1):
                        # A trace that does not fit its region is a fatal error at the capture's end: refused here.
                        self._trace_room(
                            trace_first,
                            trace_region_mb(mesh_device),
                            len(self.stacks) - i,
                            i,
                            decode_trace_mb,
                        )
                        have = work.size * banks >> 20
                        takes = int(self.capture_peak_mb * stack["rows"] / self.stacks[0]["rows"])
                        assert have >= int(1.5 * takes) + 64, (
                            f"prefill stack {i} ({stack['rows']} rows a pass): its capture's work range is {have} MB a chip, "
                            f"and a capture of that many rows takes about {takes} MB (the first stack's took "
                            f"{self.capture_peak_mb}): {int(1.5 * takes) + 64} MB are asked for (short_work_mb / HY4_SHORT_WORK_MB)"
                        )
                        # the next stack's capture: its range is the only free DRAM (the first capture never wrote it)
                        held = RS.buffers(mesh_device, "DRAM")
                        work.plug()
                        work.open()
                        with DramPeak(mesh_device) as peak:
                            stack["bridge"].capture()
                            ttnn.synchronize_device(mesh_device)
                        used, outside = work.close(held)
                        assert not outside, (
                            f"prefill stack {i}'s capture left DRAM buffers outside its work range (they would lie where "
                            f"another capture's temporaries can be): {outside}"
                        )
                        stack["pf"] = StackPrefill(
                            stack["bridge"].runtime,
                            stack["bridge"].kv_caches,
                            mesh_device,
                            pb.MESH,
                            trace=True,
                            enter=stack["bridge"].ccl,
                        )
                        logger.info(
                            f"HY4_PDM prefill stack {i} ({stack['rows']} rows a pass): captured in a work range of its own "
                            f"({work.size * banks >> 20} MB a chip at {work.address}; its temporaries took at least "
                            f"{peak.mb} MB, {peak.samples} samples; it left {used * banks >> 20} MB allocated inside the "
                            f"range); trace region after it: {trace_region(mesh_device)}"
                        )
                else:  # (the mock builds no stack: the later stacks' work ranges go through their steps all the same)
                    for work in self.work_reserves:
                        held = RS.buffers(mesh_device, "DRAM")
                        work.plug()
                        work.open()
                        _, outside = work.close(held)
                        assert not outside, outside
            if not has_decode:
                self.append, self.latent_scale = append_form(
                    [s["bridge"].kv_caches.kvpe for s in self.stacks], self.checkpoint, rounding=fp8_rounding
                )
                before = RS.buffers(mesh_device, "DRAM")
                if self.reserve is not None:
                    self.reserve.plug()
                    self.reserve.open()
                if self.pooled:
                    self._make_copies()
                if self.reserve is not None:
                    _, outside = self.reserve.close(before)
                    assert not outside, f"DRAM tensors of KvCopy outside the prefill-only reserve: {outside}"
                self.max_positions = int(max_positions)
                self.supports_logits = False
                self._at_capture = before
                inside = self.work_area_check()
                assert not inside, (
                    f"DRAM buffers allocated after the stack's capture lie where the capture's tensors can be: "
                    f"{inside[:6]}"
                )
                self.work_area_built = self.work_area_books("build")
                logger.info(
                    f"HY4_PDM PrefillDecodeModel [role=prefill]: {self.layers} layers, {self.max_positions} positions "
                    f"a row, prefill stack {prefill_layout} built in {t_stack:.0f} s, pool {self.pool_frames} frames "
                    f"({sum(st.bytes_per_chip() for _, st in self.pool) >> 20} MB a chip), no decode model; "
                    f"copies: {self.copy_summary}; DRAM a chip {pb.dram(mesh_device)}; "
                    f"trace region: {trace_region(mesh_device)}"
                )
                return
            before = RS.buffers(mesh_device, "DRAM")
            if self.reserve is not None:
                self.reserve.plug()
                self.reserve.open()
            t1 = time.perf_counter()
            # The host's allocator books around every capture of the decode side (the restore, the step and its tail,
            # the copies): what is allocated after one of them is reported against where its temporaries were
            # (model/capture_books.py; logged below, not asserted). HY4_CAPTURE_BOOKS=0: not recorded.
            if os.environ.get("HY4_CAPTURE_BOOKS", "1") == "1":
                from models.experimental.hy4_preview.fused.model.capture_books import CaptureBooks

                self.capture_books = tracing.books = CaptureBooks(mesh_device)
            # (the append follows the stacks' pack: APPEND_FORMS; role="decode" follows fp8_rounding / HY4_KV_FP8_ROUNDING)
            append, latent_scale = append_form(
                [s["bridge"].kv_caches.kvpe for s in self.stacks], self.checkpoint, rounding=fp8_rounding
            )
            self.append, self.latent_scale = append, latent_scale
            self.dm = dm = DecodeModel(
                mesh_device,
                mtp=self.draft_steps is not None,
                **({"dfly": True} if self.dfly else {}),
                **({} if latent_eps is None else {"latent_eps": float(latent_eps)}),
                **({} if drafter is None else {"drafter": drafter}),
                layers=self.layers,
                max_positions=int(max_positions),
                trace=True,
                keep_logits=keep_logits,
                check_every=check_every,
                mlp_split=mlp_split,
                append=append,
                latent_scale=latent_scale,
                stores=stores,
                tables=self.pooled,
                **({"shard_tables": True} if self.shard_tables else {}),
                **(
                    dict(
                        expert_order="shared",
                        shared_streams={n: (self.shared.gate_up(n), self.shared.down(n)) for n in self.shared_layers},
                    )
                    if self.shared_layers
                    else {}
                ),
            )
            self.max_positions, self.supports_logits = dm.max_positions, dm.supports_logits
            if drafter is not None:  # (the range's term for the draft section: DRAFTER_MB)
                assert drafter.dram_added <= DRAFTER_MB << 20, (
                    f"the draft section takes {drafter.dram_added >> 20} MiB of DRAM a chip, the decode range has "
                    f"DRAFTER_MB = {DRAFTER_MB} for it"
                )
            if attach_drafter is not None:
                assert drafter is not None and dm.walk, "attach_drafter: a drafter and the walk (HY4_DM_WALK=1)"
                drafter.attach_serving(head=attach_drafter)
            if self.on_decode_built is not None:
                self.on_decode_built(self)
            if self.draft_steps is not None:
                self._make_draft()
            # the warm-up inside the range: pass 1 compiles the step; the restore program; pass 2 is the step's capture.
            # The pass in the form of R4 (WP8: a drafter whose steps follow the layout): two passes compile its forms
            # (a plain pass with one step: the section, the step and the verify behind them; one with none: the verify
            # alone) and two capture them
            r4 = bool(getattr(dm, "_r4", False))
            if r4:
                dm.warm_section(1)
            dm.step([0] * ROWS, [0] * ROWS)
            if r4:
                dm.warm_section(0)
                dm.step([0] * ROWS, [1] * ROWS)
            if has_prefill:
                self._mark_per_step([0] * ROWS, [1 + r4] * ROWS)
                if self.pooled:  # (the frame tables: written again after every prefill pass, not the restore's)
                    dm.st.hw.mark_per_step(*dm.table_tensors())
                # (the MLP half's live-row word: the host writes it when the set of active rows changes; kept out of the
                # restore's image, which would be stale after every such write, and written again after a prefill pass)
                dm.st.hw.mark_per_step(*dm.live_row_tensors())
                self.restore = dm.st.make_restore()
                self.restore.launch()  # (compiled here, before the step's capture; the step is at rest: it changes nothing)
                ttnn.synchronize_device(mesh_device)
                if not is_mock():
                    self.restore_trace, _ = tracing.capture(mesh_device, self.restore.launch, "the restore")
                    ttnn.synchronize_device(mesh_device)
            if r4:
                dm.warm_section(1)
                dm.step([0] * ROWS, [2] * ROWS)
                dm.warm_section(0)
                dm.step([0] * ROWS, [3] * ROWS)
            else:
                dm.step([0] * ROWS, [1] * ROWS)
            if self.pooled:
                if has_prefill:
                    self._make_copies()
                dm.set_tables([None] * ROWS)  # (no row has a conversation: every table unmapped)
            tracing.books = None  # (the build's captures are made)
            used = 0
            if self.reserve is not None:
                used, outside = self.reserve.close(before)
                assert not outside, f"DRAM tensors of the decode side outside the reserved range: {outside}"
            self._at_capture = before
            if has_prefill:
                inside = self.work_area_check()
                assert not inside, (
                    f"DRAM buffers allocated after the stack's capture lie where the capture's tensors can be (a replay "
                    f"writes over them): {inside[:6]}"
                )
            self._log_capture_books()
            if has_prefill:
                self.work_area_built = self.work_area_books("build")
            status = {} if is_mock() else dm.status()
            assert not status, f"the warm-up left a status: {str(status)[:600]}"
            for r in range(ROWS):
                dm.reset_row(r)
            if not has_prefill:
                logger.info(
                    f"HY4_PDM PrefillDecodeModel [role=decode]: {self.layers} layers, {self.max_positions} positions "
                    f"a row, decode model and capture in {time.perf_counter() - t1:.0f} s (no prefill stack or "
                    f"workbench; experts of layers {self.shared_layers or 'none'} in shared order); pool "
                    f"{self.pool_frames} frames ({self.pool_frames * kv_frames.FRAME_TOKENS} positions; latent store "
                    f"{self.pool[0][1].slots} x {self.pool[0][1].cap}, key store {self.pool[1][1].slots} x "
                    f"{self.pool[1][1].cap}: {sum(st.bytes_per_chip() for _, st in self.pool) >> 20} MB a chip); "
                    f"DRAM a chip {pb.dram(mesh_device)}; trace region: {trace_region(mesh_device)}"
                )
                return
            if self.pooled:
                logger.info(
                    f"HY4_PDM workbench + pool: workbench {self.bench_frames} frames ({self.bench_frames * kv_frames.FRAME_TOKENS} "
                    f"positions), pool {self.pool_frames} frames ({self.pool_frames * kv_frames.FRAME_TOKENS} positions; latent "
                    f"store {self.pool[0][1].slots} x {self.pool[0][1].cap}, key store {self.pool[1][1].slots} x {self.pool[1][1].cap}: "
                    f"{sum(st.bytes_per_chip() for _, st in self.pool) >> 20} MB a chip), the longest conversation "
                    f"{self.max_positions} positions; copies: {self.copy_summary}"
                )
            logger.info(
                f"HY4_PDM PrefillDecodeModel: {self.layers} layers, {self.max_positions} positions a row, prefill stack "
                f"{prefill_layout} built in {t_stack:.0f} s, decode model and both captures in {time.perf_counter() - t1:.0f} s "
                f"({used * banks >> 20} MB a chip of a {reserve >> 20} MB reserve; experts of layers "
                f"{self.shared_layers or 'none'} in one copy); the DRAM free at the stack's capture: {len(self._capture_free)} "
                f"blocks a bank, {sum(min(hi, self._bank_bytes()) - lo for lo, hi in self._capture_free if lo < self._bank_bytes()) * banks >> 20} MB a chip, "
                f"none of the {len(RS.buffers(mesh_device, 'DRAM')) - len(before)} buffers allocated since lies in them; "
                f"{self.restore.summary()}; "
                f"DRAM a chip {pb.dram(mesh_device)}; trace region with every capture: {trace_region(mesh_device)}"
            )
        except BaseException:
            tracing.books = None
            self.close()
            raise

    def _load_shared(self):
        """The shared layers' tensors, loaded before anything else of either model, and registered for the stack's
        build (tt/hy4/shared_experts.py: the prefill block builds a registered layer's MoE sliced on views of them).
        The registry is cleared when the tensors go (close)."""
        if not self.shared_layers:
            return
        from models.experimental.hy4_preview.fused.moe.shared import SharedLayers

        self.shared = SharedLayers(self.mesh, self.shared_layers)
        self.shared.register()
        logger.info(
            f"HY4_PDM shared experts: layers {self.shared_layers} loaded from {self.shared.root} (gate | up and down, "
            f"{self.shared.bytes_per_chip() >> 20} MB a chip); DRAM a chip {pb.dram(self.mesh)}"
        )

    def _mark_per_step(self, tokens, positions):
        """The L1 tensors the host writes before EVERY step: found by writing a step's inputs once more and seeing which
        registered tensors were written. The restore leaves them alone and its image is not stale because of them."""
        hw = self.dm.st.hw
        before = {a: e.writes for a, e in hw.live().items()}
        self.dm._inputs(tokens, positions)
        ttnn.synchronize_device(self.mesh)
        for a, e in hw.live().items():
            if e.writes != before.get(a):
                e.per_step = True

    # ------------------------------------------------------------------------------------------ the capture's DRAM
    def _free_dram(self):
        """[(address, end)] of the free DRAM inside a bank (first chip; every chip allocates alike): the gaps between
        the allocated buffers, and everything above the last one."""
        taken = sorted((a, a + size) for (_, a), size in RS.buffers(self.mesh, "DRAM").items())
        gaps, at = [], 0
        for a, b in taken:
            if a > at:
                gaps.append((at, a))
            at = max(at, b)
        return gaps + [(at, 1 << 62)]

    def _bank_bytes(self) -> int:
        v = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        return int(v.total_bytes_per_bank)

    def work_area_check(self) -> list:
        """The DRAM buffers allocated since the stack's capture that intersect the DRAM that was free at the capture
        (where the trace's own tensors are: every replay writes there): [(address, bytes a bank)]. Must be empty
        when the device is at rest (during a prefill pass the pass's input and metadata record are there, by the
        stack's design: they are copied into the trace's persistent inputs before the replay)."""
        now = RS.buffers(self.mesh, "DRAM")
        new = [(a, size) for (name, a), size in now.items() if (name, a) not in self._at_capture]
        return sorted((a, size) for a, size in new if any(a < hi and lo < a + size for lo, hi in self._capture_free))

    def _log_capture_books(self) -> None:
        """At the build's end: per capture of the decode side, what was allocated after it against the DRAM it used
        for temporaries (the host's books; logged, not asserted)."""
        books = self.capture_books
        if books is None:
            return
        try:
            rows = books.report()
            for r in rows:
                used = r["in_used"]
                logger.info(
                    f"HY4_PDM capture books: {r['label']}: free before it {r['free_blocks']} blocks a bank, "
                    f"{r['free_mb']} MB a chip; its temporaries (sampled, {r['samples']} samples) {r['peak_mb']} MB a "
                    f"chip; it left {r['left']} buffers allocated; allocated after it and alive: {r['later']} buffers, "
                    f"of them in DRAM that was free before it {r['in_free']['buffers']} ({r['in_free']['mb']} MB a "
                    f"chip), where its temporaries were {used['buffers']} ({used['mb']} MB a chip)"
                    + (f" {used['first']}" if used["buffers"] else "")
                )
            hit = [r["label"] for r in rows if r["in_used"]["buffers"]]
            logger.info(
                f"HY4_PDM capture books: {len(rows)} captures of the decode side; with temporaries (sampled): "
                f"{[r['label'] for r in rows if r['peak_mb'] > 0] or 'none'}; captures whose temporaries' DRAM holds a "
                f"buffer allocated after them: {hit or 'none'}; the host's books took {1e3 * books.seconds:.0f} ms of "
                f"the build"
            )
        except Exception as error:  # (a report: never the reason a build fails)
            logger.warning(f"HY4_PDM capture books: not reported ({error!r})")

    def work_area_books(self, when: str = "asked") -> dict:
        """The host's allocator books NOW against the captures of the build: no device program, no allocation. Call
        it in the thread that owns the device, with the device at rest (between two passes).
        {"when", "time", "took_ms", "prefill_passes", "stack": {"free_blocks", "free_mb": the DRAM a chip that was
        free at the stack's capture, "buffers": DRAM buffers allocated since the stack's capture that lie in it,
        "mb", "first": [[address inside a bank, bytes a chip], ..]}, "decode_captures": CaptureBooks.summary (None
        when not recorded)}. 0 buffers is the expected line in both. Logged as one line."""
        t0 = time.perf_counter()
        banks = RS.dram_view(self.mesh)["banks"]
        bank = self._bank_bytes()
        now = RS.buffers(self.mesh, "DRAM")
        new = [(a, size) for (name, a), size in now.items() if (name, a) not in self._at_capture]
        blocks = [(lo, min(hi, bank)) for lo, hi in self._capture_free if lo < bank]
        stack = WA.brief(WA.inside(new, blocks), banks)
        stack.update(free_blocks=len(blocks), free_mb=round(sum(hi - lo for lo, hi in blocks) * banks / (1 << 20), 1))
        decode = None if self.capture_books is None else self.capture_books.summary(now)
        out = {
            "when": when,
            "time": time.time(),
            "prefill_passes": self.passes,
            "stack": stack,
            "decode_captures": decode,
            "took_ms": round(1e3 * (time.perf_counter() - t0), 2),
        }
        logger.info(
            f"HY4_PDM work area [{when}]: {stack['buffers']} DRAM buffers allocated since the stack's capture lie in the "
            f"DRAM that was free at it ({stack['free_blocks']} blocks a bank, {stack['free_mb']} MB a chip)"
            + (f": {stack['mb']} MB a chip, first {stack['first']}" if stack["buffers"] else "")
            + (
                ""
                if decode is None
                else f"; decode captures ({decode['captures']}): {decode['buffers']} later buffers where a capture's "
                f"temporaries were"
                + (f": {decode['mb']} MB a chip, first {decode['first']}" if decode["buffers"] else "")
            )
            + f"; {self.passes} prefill passes since the build; the host's books in {out['took_ms']} ms"
        )
        return out

    # ------------------------------------------------------------------------------------------ workbench + pool
    def _kinds(self):
        from models.experimental.hy4_preview.fused.projections import prepare as PP

        full = sum(PP.is_full(n) for n in range(self.layers))
        lat = kv_frames.Kind(
            "latent", self.layers, kv_frames.LATENT.width, kv_frames.LATENT.shard_bytes, kv_frames.LATENT.row_stride
        )
        return lat, kv_frames.Kind("index", full, kv_frames.INDEX.width, kv_frames.INDEX.shard_bytes, 0)

    def _make_pool(self, bench, max_positions, pool_frames, need_mb):
        """The pool's two tensors, allocated before the stack's capture (so that no temporary of the capture lies
        in them) and after the ballast. bench: the stack's two cache tensors (one user slot), or None when
        ``role="decode"`` builds no prefill stack. Returns the pool tensors (the decode model's stores)."""
        mesh = self.mesh
        banks = RS.dram_view(mesh)["banks"]
        lat, idx = self._kinds()
        frames = -(-max_positions // kv_frames.FRAME_TOKENS)
        if bench is not None:
            bench_kinds = (lat, idx)
            if self.prompt_entries:  # (the stack's caches carry its MTP level's slots: a layer slot, an index slot)
                bench_kinds = (
                    kv_frames.Kind("latent", lat.layers + 1, lat.width, lat.shard_bytes, lat.row_stride),
                    kv_frames.Kind("index", idx.layers + 1, idx.width, idx.shard_bytes, 0),
                )
            self.bench = [(t, kv_frames.Store.of(kind, tuple(t.shape))) for t, kind in zip(bench, bench_kinds)]
            assert all(
                (st.slots, st.cap) == (1, frames) for _, st in self.bench
            ), f"the workbench is one user slot of {frames} frames: {[tuple(t.shape) for t in bench]}"
            self.bench_frames = frames
        if self.draft_steps is not None:  # (the pool's frames: one more layer slot, the MTP layer's cache; a copy
            # between the workbench and the pool moves the stack's 78 and leaves that slot as it is)
            lat = kv_frames.Kind("latent", lat.layers + 1, lat.width, lat.shard_bytes, lat.row_stride)
        key_tensor = None
        if self.key_slots == "frame":
            if pool_frames == "auto":
                view = RS.dram_view(mesh)
                margin = POOL_MARGIN_MB.get(self.layers, 128)
                room = view["largest"] * banks - (need_mb + margin << 20)
                pool_frames = room // (lat.frame_bytes_per_chip + idx.frame_bytes_per_chip)
                assert pool_frames >= ROWS, (
                    f"{view['free'] * banks >> 20} MB of DRAM a chip free beside the stack and the decode range: "
                    f"no room for a frame-major pool beside a pass's {need_mb} MB"
                )
            else:
                pool_frames = int(pool_frames)
                assert (
                    pool_frames >= ROWS
                ), f"key_slots='frame': pool_frames={pool_frames} must be at least {ROWS} (a frame per decode row)"
            keys = kv_frames.Store(idx, pool_frames, 1)  # (frame-major: a frame a slot)
        elif self.key_slots is not None:  # (K slots of max_positions: read through tables only)
            auto = pool_frames == "auto"
            pool_frames, keys = self._key_slots(lat, idx, frames, pool_frames, need_mb)
            if auto:
                # The key store FIRST, and the pool from what the largest free block then has: a key store of few
                # slots may fit a free block below the largest one (measured at 78 layers and 1,048,576 positions:
                # its 267 MB did, and the rule above, which takes both tensors out of the largest block, left that
                # much of the block unused: 19 frames). Never fewer frames than the rule's but for the allocator's
                # alignment; at most the key store's.
                key_tensor = kv_device.allocate(mesh, keys.geometry, keys.slots)
                ttnn.synchronize_device(mesh)
                view = RS.dram_view(mesh)
                room = view["largest"] * banks - (need_mb + POOL_MARGIN_MB.get(self.layers, 128) << 20)
                planned, pool_frames = pool_frames, min(room // lat.frame_bytes_per_chip, keys.frames)
                assert pool_frames >= ROWS, (pool_frames, planned)
                self.key_first = (planned, pool_frames)
        else:
            keys = kv_frames.Store(idx, ROWS, frames)  # (8 slots of max_positions: Stack.set_indexer's shape)
        if pool_frames == "auto":
            view = RS.dram_view(mesh)
            margin = POOL_MARGIN_MB.get(self.layers, 128)
            # (both tensors come out of the largest free block, and what is left of THAT block is where the pass
            # works: the capture's large temporaries need it in one piece)
            room = view["largest"] * banks - (need_mb + margin << 20) - keys.bytes_per_chip()
            pool_frames = min(room // lat.frame_bytes_per_chip, keys.frames)
            assert pool_frames >= ROWS, (
                f"{view['free'] * banks >> 20} MB of DRAM a chip free beside the stack and the decode range: no room "
                f"for a pool beside a pass's {need_mb} MB and the key store's {keys.bytes_per_chip() >> 20} MB"
            )
        pool_frames = int(pool_frames)
        assert 0 < pool_frames <= keys.frames, (
            f"{pool_frames} pool frames: the key store has {keys.slots} x {frames} = {keys.frames} ({keys.slots} slots "
            f"of the longest conversation)"
        )
        latent = kv_frames.Store(lat, pool_frames, 1)  # (frame-major: a frame a slot)
        self.pool = [
            (kv_device.allocate(mesh, latent.geometry, latent.slots), latent),
            (kv_device.allocate(mesh, keys.geometry, keys.slots) if key_tensor is None else key_tensor, keys),
        ]
        self.pool_frames = pool_frames
        ttnn.synchronize_device(mesh)
        if self.zero_pool:  # (every frame finite before a row can be bound to it; before the stack's capture: the
            t0 = time.perf_counter()  # fill is a program of its own and allocates nothing)
            for t, _ in self.pool:
                kv_device.zero_fill(t)
            ttnn.synchronize_device(mesh)
            self.zero_pool_s = time.perf_counter() - t0
        logger.info(
            f"HY4_PDM pool allocated: {pool_frames} frames (latent {latent.bytes_per_chip() >> 20} MB, keys "
            f"{keys.bytes_per_chip() >> 20} MB a chip"
            + (f"; zeroed by the chips in {self.zero_pool_s:.1f} s" if self.zero_pool else "; NOT zeroed: raw DRAM")
            + f"); DRAM a chip {pb.dram(mesh)}"
            + (
                ""
                if self.key_slots is None
                else (
                    f"; key_slots=frame: frame-major key store of {keys.slots} frames "
                    f"({keys.frames} key frames; 8 slots would be {ROWS * frames * idx.frame_bytes_per_chip >> 20} MB)"
                    if self.key_slots == "frame"
                    else f"; key_slots={self.key_slots}: the key store is {keys.slots} slots of {frames} frames "
                    f"({keys.frames} key frames; 8 slots would be {ROWS * frames * idx.frame_bytes_per_chip >> 20} MB)"
                )
                + (
                    ""
                    if key_tensor is None
                    else f", allocated first: {self.key_first[1]} frames where both tensors out of the largest "
                    f"block would be {self.key_first[0]}"
                )
            )
        )
        return self.pool[0][0], self.pool[1][0]

    def _key_slots(self, lat, idx, frames, pool_frames, need_mb):
        """key_slots=: (pool frames, the key store) with K slots of ``frames`` frames: K the fewest that hold the
        pool ("auto") or as given; with pool_frames="auto" the pool that fits the room beside them (the rule of
        _make_pool: the largest free block less the pass's work area and the margin)."""
        fixed = None if self.key_slots == "auto" else int(self.key_slots)
        if pool_frames == "auto":
            view = RS.dram_view(self.mesh)
            banks = view["banks"]
            margin = POOL_MARGIN_MB.get(self.layers, 128)
            room = view["largest"] * banks - (need_mb + margin << 20)
            pool_frames, slots = kv_frames.pool_for(room, lat, idx, frames, slots=fixed, most=ROWS)
            assert pool_frames >= ROWS, (
                f"{view['free'] * banks >> 20} MB of DRAM a chip free beside the stack and the decode range: no room "
                f"for a pool beside a pass's {need_mb} MB and a key store of {slots} slots"
            )
        else:
            pool_frames = int(pool_frames)
            slots = kv_frames.key_slots_for(pool_frames, frames, most=ROWS) if fixed is None else fixed
        keys = kv_frames.Store(idx, slots, frames)
        assert keys.frames >= ROWS, f"a key store of {slots} x {frames} frames: a frame a row at the start ({ROWS})"
        return pool_frames, keys

    def _make_draft(self):
        """The draft form's tensors, inside the decode range and before the first step: the block input on the
        device (the token table through the model's IN kernel, the hidden half's 32 programs, the gather) and the
        fill's and the steps' own tensors (DecodeModel.set_draft_input: the range form, every live row runs the
        steps). The block input's parameter pages are L1 tensors the host writes once: they are in the registry
        before the restore is made."""
        from models.experimental.hy4_preview.fused.mtp import block_input as BI

        t0 = time.perf_counter()
        parts = BI.Parts()
        # (the kept table is used only with the stamp of this checkpoint and layer; made again when it is not:
        # block_input.token_table, which logs the file it loaded or why it made the table)
        table = BI.token_table(parts, None, MTP_TABLE_DIR)
        self.dm.set_draft_input(BI.DeviceBlockInput(self.dm, parts, table), steps=self.draft_steps)
        ttnn.synchronize_device(self.mesh)
        logger.info(
            f"HY4_PDM draft form: the block input on the device and {self.draft_steps} draft steps (blocks of up to "
            f"{self.dm.max_block} rows) in {time.perf_counter() - t0:.0f} s; DRAM a chip {pb.dram(self.mesh)}"
        )

    @property
    def max_block(self) -> int:
        """Rows of the widest verify block (1: the model has no drafts; the DFly2 form: 7)."""
        return 1 if self.draft_steps is None and not self.dfly else self.dm.max_block

    @property
    def walk(self) -> bool:
        """The decode model walks the blocks on the device (DecodeModel(walk=True) / HY4_DM_WALK=1): decode_blocks
        takes ``ahead``; ``in_flight``, ``drop_flight``."""
        return bool(getattr(self.dm, "walk", False)) and (self.draft_steps is not None or self.dfly)

    @property
    def in_flight(self) -> bool:
        return self.walk and self.dm.in_flight

    def drop_flight(self) -> int:
        return self.dm.drop_flight() if self.walk else 0

    def _decode_blocks_walk(self, blocks, ahead) -> list:
        """decode_blocks on a model that walks the blocks on the device (DecodeModel.decode_blocks_walk). A pass in
        flight was queued behind the pass before with nothing in between: no table is stale and no start changed.
        Otherwise the pass is host-written: the tables again if a prefill pass wrote over them, and the draft starts
        of ALL the rows a block has in the layout (rows[0] .. rows[0] + want), not only of the rows it runs now: the
        rows the cut left out come alive in a pass the device makes itself, which writes nothing."""
        dm = self.dm
        if dm.in_flight:
            assert not self._tables_stale, "a decode pass is queued ahead and the tables are stale: a prefill pass ran"
        else:
            if self._tables_stale:
                self.table_s += dm.rewrite_tables()
                self.table_writes += 1
                self._tables_stale = False
            if not self.dfly:  # (the MTP layer's starts; the DFly2 form has no layer of its own)
                starts = list(dm.draft_start)
                for b in blocks:  # (prompt_entries: the layer has its entries of the prompt too: from position 0)
                    for row in range(int(b.rows[0]), int(b.rows[0]) + int(b.want) + 1):
                        starts[row] = 0 if self.prompt_entries else int(getattr(b, "start", 0))
                dm.set_draft_starts(starts)
        return dm.decode_blocks_walk(blocks, ahead)

    def decode_blocks(self, blocks, ahead=False) -> list:
        """One decode pass of verify blocks (fused/serve/engine.py Block): DecodeModel.decode_blocks on the pool.
        Every row of a block is bound to the block's conversation (set_tables with the same frames). Returns
        [(accepted, tokens, drafts)] in order. ahead (a model with ``walk`` only): the next decode pass queued
        behind this one's read (DecodeModel.decode_blocks_walk)."""
        assert self.pooled and (
            self.draft_steps is not None or self.dfly
        ), "PrefillDecodeModel(pool_frames=, draft_steps= or dfly=True)"
        if self.walk:
            return self._decode_blocks_walk(blocks, ahead)
        assert not ahead, "ahead: a model built with HY4_DM_WALK=1"
        return self.decode_blocks_host(blocks)

    def decode_blocks_host(self, blocks) -> list:
        """decode_blocks as a pass the host writes whole (DecodeModel.decode_blocks): every pass of a model without
        ``walk``; on a model with it (no pass queued ahead) for blocks the walk does not take: a block with
        ``forced`` next tokens (a prompt fed by decode passes: fused/mtp/tests/test_prompt_entries.py)."""
        assert self.pooled and (
            self.draft_steps is not None or self.dfly
        ), "PrefillDecodeModel(pool_frames=, draft_steps= or dfly=True)"
        assert not self.in_flight, "a decode pass is queued ahead: decode_blocks collects it (or drop_flight)"
        if self._tables_stale:
            self.table_s += self.dm.rewrite_tables()
            self.table_writes += 1
            self._tables_stale = False
        dm = self.dm
        if self.dfly:  # (no MTP layer: no starts)
            return dm.decode_blocks(blocks)
        starts = list(dm.draft_start)
        for b in blocks:  # (the MTP layer has entries from the request's first decode position on: the fill's and
            for row in b.rows:  # the steps' range starts there; the chips' page is written when a value changed;
                # prompt_entries: the layer has its entries of the prompt too: from position 0)
                starts[row] = 0 if self.prompt_entries else int(getattr(b, "start", 0))
        dm.set_draft_starts(starts)
        return dm.decode_blocks(blocks)

    def _make_copies(self):
        """The three copies, each a KvCopy program a kind (a kind's frame numbers are its own tensor's: Store.number),
        launched once with an empty plan and captured as ONE trace a copy. After the decode step's L1 tensors exist:
        the dispatcher refuses a program whose circular buffers reach an allocated L1 tensor, so a copy that compiles
        here writes none of them (asserted below from the buffers' sizes as well)."""
        from models.experimental.hy4_preview.fused.kv_store.copy import KvCopy

        mesh = self.mesh
        self.copies, sizes = {}, {}
        for name, (src, dst) in (
            ("in", (self.pool, self.bench)),
            ("out", (self.bench, self.pool)),
            ("pool", (self.pool, self.pool)),
        ):
            ops = []
            for (s_t, s_st), (d_t, d_st) in zip(src, dst):
                op = KvCopy(mesh, [(s_t, s_st.geometry, d_t, d_st.geometry)])
                op.check(s_st.slots, d_st.slots)
                op.set_pairs([])
                op.compile() if is_mock() else op()
                ops.append(op)
                # (its buffers: two plan pages, depth + write_batch packets of the kind)
                sizes[name] = max(
                    sizes.get(name, 0),
                    2 * 4 * 512 + (op.depth + op.write_batch) * (s_st.kind.shard_bytes // op.packets(s_st.kind)),
                )
            ttnn.synchronize_device(mesh)
            trace = None
            if not is_mock():
                trace, _ = tracing.capture(mesh, lambda ops=ops: [op() for op in ops], f"the copy {name}")
                ttnn.synchronize_device(mesh)
            self.copies[name] = (ops, trace, [st for _, st in src], [st for _, st in dst])
        lowest = min((a for (kind, a) in RS.buffers(mesh, "L1")), default=None)
        self.copy_summary = (
            f"3 traces of 2 programs; a copy's circular buffers take at most {max(sizes.values())} B of a copier core's "
            f"L1 from its start, the lowest L1 tensor is at {lowest}"
        )

    def _copy(self, name, pairs) -> None:
        assert self.pooled, "PrefillDecodeModel(pool_frames=)"
        if self.copies is None:
            raise RuntimeError(f"PrefillDecodeModel(role={self.role!r}) has no workbench copy programs")
        from models.experimental.hy4_preview.fused.kv_store.copy import MAX_PAIRS

        ops, trace, src, dst = self.copies[name]
        pairs = [(int(a), int(b)) for a, b in pairs]
        t0 = time.perf_counter()
        for first in range(0, len(pairs), MAX_PAIRS):
            part = pairs[first : first + MAX_PAIRS]
            for op, s_st, d_st in zip(ops, src, dst):
                op.set_pairs([(s_st.number(a), d_st.number(b)) for a, b in part])
            if not is_mock():
                ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(self.mesh)
        self.copy_s += time.perf_counter() - t0
        self.copy_frames += len(pairs)

    def copy_in(self, pairs) -> None:
        """[(pool frame, workbench frame)]: frames of the pool into the workbench (a conversation's prefix before a
        pass that starts above 0)."""
        self._copy("in", pairs)

    def copy_out(self, pairs) -> None:
        """[(workbench frame, pool frame)]: the frames the passes wrote, into the conversation's pool frames. None
        of them may be in the table of a row that decodes meanwhile (nothing decodes meanwhile: one device)."""
        self._copy("out", pairs)

    def copy_pool(self, pairs) -> None:
        """[(pool frame, pool frame)]: inside the pool (a fork); no frame both read and written."""
        self._copy("pool", pairs)

    def prefill_bench(self, ids, start: int, end: int) -> None:
        """ONE pass of the prefill stack in the workbench: tokens ids[start:end] at positions [start, end); start a
        multiple of prefill_grid, 0 < end - start <= prefill_chunk; the workbench holds [0, start) of the same
        conversation (earlier passes, or copy_in). Then the restore trace (when a decode model exists)."""
        assert self.pooled, "PrefillDecodeModel(pool_frames=)"
        if self.role == "decode":
            raise RuntimeError("PrefillDecodeModel(role='decode') has no prefill stack or workbench")
        assert start % self.prefill_grid == 0 and 0 < end - start <= self.prefill_chunk, (start, end)
        assert end <= len(ids) and end <= self.bench_frames * kv_frames.FRAME_TOKENS, (end, len(ids), self.bench_frames)
        if is_mock():
            return
        t0 = time.perf_counter()
        for a, b in self._pass_runs(start, end):
            self._stack_for(b - a)(0, a, b, ids)
        t1 = time.perf_counter()
        if self.restore_trace is not None:
            assert not self.restore.stale(), "the restore image is stale: a stored L1 tensor was written since it was made"
            ttnn.execute_trace(self.mesh, self.restore_trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(self.mesh)
        else:
            ttnn.synchronize_device(self.mesh)
        t2 = time.perf_counter()
        self.passes, self.prefill_s, self.restore_s = (
            self.passes + 1,
            self.prefill_s + t1 - t0,
            self.restore_s + (t2 - t1 if self.restore_trace is not None else 0.0),
        )
        if self.dm is not None:
            self._tables_stale = True  # (the stack's programs write over the L1 the tables are in)
            self.dm._rows_mask = None  # (and over the live-row word: written again with the next pass's inputs)

    @staticmethod
    def _trace_room(first, now, captures: int, i: int, decode_mb: int = TRACE_DECODE_MB) -> None:
        """Refuse (AssertionError) the capture of prefill stack ``i`` when the trace region cannot hold it and the
        ``captures`` - 1 stack captures after it: every stack's trace is the same programs, so each is taken as
        the first one's (``first`` = (used, size) after it, ``now`` = (used, size) now, MB a chip; the later ones
        measured smaller: 133.8 against 141.0 MB, fused 46.1 against 51.0), with ``decode_mb`` for the decode
        side's captures (TRACE_DECODE_MB; TRACE_DECODE_R4_MB with the drafter on the device). The two-stack form of record (320 MB, the default programs: 141 + 134 + 4) passes it.
        None (the device does not say): no check."""
        if first is None or now is None:
            return
        a_stack = first[0] + 1
        need = captures * a_stack + decode_mb
        assert now[1] - now[0] >= need, (
            f"prefill stack {i}: the trace region has {now[1] - now[0]} MB a chip free ({now[0]} of {now[1]} used) and "
            f"{captures} stack capture(s) of about {a_stack} MB (the first stack's took {first[0]}) and the decode "
            f"side's {decode_mb} MB are still to come: {need} MB are asked for; open the mesh with a larger "
            f"trace region (trace_region_bytes())"
        )

    def _pass_runs(self, start: int, end: int) -> list:
        """The stack runs of ONE pass [start, end): [(start, end)]; with HY4_SHORT_TWICE and a routed short stack of
        R rows beside the long one, a pass of R < tokens <= 2 R is two runs of the short stack, [start, start + R)
        and [start + R, end) (R is a multiple of the grid, so the second run starts on the grid too)."""
        if getattr(self, "short_twice", False) and self.short_routed and len(self.stacks) > 1:
            r = min(s["rows"] for s in self.stacks[1:])
            # (not where a stack of at most 2 R rows takes the pass in ONE run: the 2,048-row stack beside 1,024)
            one = min([s["rows"] for s in self.stacks if end - start <= s["rows"]], default=0)
            if r < end - start <= 2 * r and r % self.prefill_grid == 0 and one > 2 * r:
                self.twice = getattr(self, "twice", 0) + 1
                return [(start, start + r), (start + r, end)]
        return [(start, end)]

    def _stack_for(self, tokens: int):
        """The stack a pass of ``tokens`` tokens runs on: the one with the fewest rows that holds them (a short stack
        that is not routed, short_caches="own", takes none)."""
        fits = [s for i, s in enumerate(self.stacks) if tokens <= s["rows"] and (i == 0 or self.short_routed)]
        stack = min(fits, key=lambda s: s["rows"])
        stack["passes"] = stack.get("passes", 0) + 1
        return stack["pf"]

    def _require_decode(self) -> None:
        if self.dm is None:
            raise RuntimeError(f"PrefillDecodeModel(role={self.role!r}) has no decode model")

    def set_tables(self, frames) -> None:
        """frames[r]: the pool frames of decode row r's conversation in order; None or []: no conversation."""
        assert self.pooled, "PrefillDecodeModel(pool_frames=)"
        self._require_decode()
        self.table_s += self.dm.set_tables(frames)
        self.table_writes += 1
        self._tables_stale = False

    def decode(self, steps, want_logits: bool = False):
        """One decode pass. steps: (row, input token, position) of the active rows, a row at most once; the row's
        conversation is the one set_tables bound it to, and it holds positions [0, position) (the pass writes row
        ``position`` of every layer into the pool). Returns the next token of each step, in order (with
        want_logits: also the pass's logits [8, vocab], by row)."""
        assert self.pooled, "PrefillDecodeModel(pool_frames=)"
        self._require_decode()
        if self._tables_stale:
            self.table_s += self.dm.rewrite_tables()
            self.table_writes += 1
            self._tables_stale = False
        if self.draft_steps is not None or self.dfly:  # (a plain pass of a model with blocks: every row advances by
            self.dm.set_advance(None)  # one; a verify block before left its width)
        tokens, positions = [None] * ROWS, [0] * ROWS
        for row, token, position in steps:
            assert tokens[row] is None, f"row {row} twice in one pass"
            if self.dm.next_position(row) != int(position):
                self.dm.bind_row(row, int(position))
            tokens[row], positions[row] = int(token), int(position)
        out = self.dm.step(tokens, positions, want_logits)
        ids, logits = out if want_logits else (out, None)
        ids = [ids[row] for row, _, _ in steps]
        return (ids, logits) if want_logits else ids

    # ------------------------------------------------------------------------------------------ the interface
    def reset_row(self, row: int, keep: int = 0) -> None:
        self._require_decode()
        self.dm.reset_row(row, keep)

    def step(self, tokens, positions, want_logits: bool = False):
        self._require_decode()
        return self.dm.step(tokens, positions, want_logits)

    def prefill(self, row: int, ids, start: int, end: int) -> None:
        """ONE pass of the prefill stack: tokens ids[start:end] of row ``row`` at positions [start, end). start is a
        multiple of prefill_grid, 0 < end - start <= prefill_chunk, and the row holds ids[:start] at positions
        [0, start) already. No row decodes meanwhile. Afterwards the row holds [0, end) and its next position is
        ``end``; the decode step's L1 state is restored."""
        if self.role == "decode":
            raise RuntimeError("PrefillDecodeModel(role='decode') has no prefill stack")
        assert not self.pooled, "the workbench + pool form: prefill_bench"
        assert 0 <= row < ROWS, row
        assert start % self.prefill_grid == 0 and 0 < end - start <= self.prefill_chunk, (start, end)
        assert end <= len(ids) and end < self.max_positions, (end, len(ids), self.max_positions)
        assert start <= self.dm.next_position(
            row
        ), f"row {row}: a pass from {start}, but the row holds positions below {self.dm.next_position(row)} only"
        if is_mock():
            self.dm.adopt_row(row, end)
            return
        t0 = time.perf_counter()
        for a, b in self._pass_runs(start, end):
            self._stack_for(b - a)(row, a, b, ids)
        t1 = time.perf_counter()
        assert not self.restore.stale(), "the restore image is stale: a stored L1 tensor was written since it was made"
        ttnn.execute_trace(self.mesh, self.restore_trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(self.mesh)
        t2 = time.perf_counter()
        self.passes, self.prefill_s, self.restore_s = (
            self.passes + 1,
            self.prefill_s + t1 - t0,
            self.restore_s + t2 - t1,
        )
        self.dm._rows_mask = None  # (the live-row word is not the restore's: written again with the next pass's inputs)
        self.dm.adopt_row(row, end)

    # ------------------------------------------------------------------------------------------ host views
    def next_position(self, row: int) -> int:
        self._require_decode()
        return self.dm.next_position(row)

    def read_logits(self):
        self._require_decode()
        return self.dm.read_logits()

    def read_selection(self):
        self._require_decode()
        return self.dm.read_selection()

    def status(self) -> dict:
        self._require_decode()
        return self.dm.status()

    def release_trace(self):
        if self.dm is not None:
            self.dm.release_trace()

    # ------------------------------------------------------------------------------------------ open / close
    @classmethod
    def open(cls, trace_region_size=None, **kwargs) -> "PrefillDecodeModel":
        """Open the 8x4 mesh (decode_model.mesh_requirements with this module's trace region: trace_region_bytes() of
        the stacks asked for) and build the model on it; the mesh is then this object's to close."""
        from models.experimental.hy4_preview.checkpoint import checkpoint
        from tt_py_test_utils_common.device_params import get_updated_device_params

        # the constructor's checkpoint refusals (the MTP form on tencent/Hy4, an eps not the stack's or the
        # checkpoint's) made here too, before the Galaxy's mesh is opened for a model that would be refused
        ck = checkpoint()
        refuse_draft_form(ck, kwargs.get("draft_steps"), kwargs.get("prompt_entries"))
        serving_latent_eps(ck, kwargs.get("latent_eps"))
        if trace_region_size is None:  # (the switch by argument or, as __init__ reads it, by the environment)
            if kwargs.get("role") == "decode":
                trace_mb = TRACE_DECODE_R4_MB if kwargs.get("attach_drafter") is not None else TRACE_DECODE_MB
                trace_region_size = trace_mb << 20
            else:
                short = _ints(kwargs.get("prefill_short") or os.environ.get("HY4_PREFILL_SHORT", ""))
                long = kwargs.get(
                    "prefill_long", "prefill_short" in kwargs or os.environ.get("HY4_PREFILL_LONG", "1") != "0"
                )
                trace_region_size = trace_region_bytes(len(short) + 1 if short and long else 1)

        # (HY4_RING_EXTRA=16384: the kernel config ring that much longer, fused/model/program.py worker_l1_size,
        # goal50/model2/REQUEST_RING.md. The DEFAULT ring unless it is set: the one serving life on the longer ring,
        # g50e_serve_r6n, ended in a device timeout of the stack's traced pass that is not explained.)
        ring = int(os.environ.get("HY4_RING_EXTRA", "0"))
        params = get_updated_device_params(
            dict(pb.device_params(), trace_region_size=int(trace_region_size), worker_l1_size=worker_l1_size(ring))
        )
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
        model = None
        try:
            model = cls(mesh, **kwargs)
        finally:
            if model is None:
                for submesh in mesh.get_submeshes():
                    ttnn.close_mesh_device(submesh)
                ttnn.close_mesh_device(mesh)
                ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        model._opened = True
        return model

    def close(self) -> None:
        """Both traces released, the registry taken off ttnn, the stack released (its trace before the mesh closes:
        tt_prefill_runtime.release_trace), the mesh closed if open() opened it. Call it from the thread that built the
        model, once, after the last pass. Safe on a half-built model."""
        from models.experimental.hy4_preview.fused.model import hostwrites

        # (the books at the model's end, before anything is released: logged, never the reason a close fails)
        if getattr(self, "work_area_built", None) is not None and not self._work_area_at_close:
            self._work_area_at_close = True
            try:
                self.work_area_closed = self.work_area_books("shutdown")
            except Exception as error:
                logger.warning(f"HY4_PDM work area [shutdown]: not read ({error!r})")
        steps = []
        for _, trace, _, _ in (self.copies or {}).values():
            if trace is not None:
                steps.append(lambda trace=trace: ttnn.release_trace(self.mesh, trace))
        if self.restore_trace is not None:
            steps.append(lambda: ttnn.release_trace(self.mesh, self.restore_trace))
        if self.dm is not None:
            steps.append(self.dm.release_trace)
        steps.append(hostwrites.uninstall)
        if self.reserve is not None:
            steps.append(self.reserve.release)
        for work in getattr(self, "work_reserves", []):
            steps.append(work.release)
        for held in getattr(self, "l1_reserves", []):
            steps.append(held.release)
        # (a later stack first: it holds the first one's weights and caches by reference, and its own TT_CCL)
        for stack in reversed(getattr(self, "stacks", [])):
            steps.append(stack["bridge"].close)
        if self.bridge is not None and not getattr(self, "stacks", []):
            steps.append(self.bridge.close)

        def free_shared():
            if self.shared is not None:
                self.shared.close()
            self.shared = None

        steps.append(free_shared)

        def free_pool():
            for tensor, _ in self.pool or []:
                ttnn.deallocate(tensor)
            self.pool = None

        steps.append(free_pool)
        errors = []
        for step in steps:
            try:
                step()
            except Exception as error:  # (keep going: a half-released model must not stop the mesh from closing)
                errors.append(f"{getattr(step, '__name__', 'step')}: {error}")
        self.restore_trace = self.dm = self.reserve = self.bridge = self.copies = None
        self.stacks, self.work_reserves = [], []
        if getattr(self, "_opened", False):
            self._opened = False
            for submesh in self.mesh.get_submeshes():
                ttnn.close_mesh_device(submesh)
            ttnn.close_mesh_device(self.mesh)
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        assert not errors, f"closing the model: {errors}"
