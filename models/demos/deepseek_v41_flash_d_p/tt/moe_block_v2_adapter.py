# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's MoE layer on Marko Staletovic's MoE block as merged in his stack (mstaletovic/moe-block-65124-
split-rows: models/demos/moe_block/tt/moe_block.py MoEBlock on the C++ ops of ttnn/cpp/.../experimental/moe_block),
run on this branch's fork of those ops, ttnn.bringup.moe_block (ttnn/ttnn/bringup/moe_block_ttnn): setting
MOE_BLOCK_SRC=block (MOE_IMPL=block, MOE_HEAD=fused). The same layer interface as tt/moe_block_main_adapter.py's
(MOE_BLOCK_SRC=main, his older block, kept as the fallback):

    x  ffn_norm [1, 1, S/SP, H/TP] bf16 TILE (OWN_ROWS: the chip's own rows [1, 1, S/(SP TP), H])
    -> moe_head (x gather, shared expert, router, routing exchange + planner, dispatch prep) -> sparse 2D dispatch ->
       routed experts + combine (one program) -> the tail
    -> [1, 1, S/SP, H/TP] (OWN_ROWS: [1, 1, S/(SP TP), H]) bf16 (fp32 under GLUE_FOLD=off)

Split rows (MOE_BLOCK_SPLIT_ROWS, Marko's tip): the ops send a token row in two fabric packets when the mesh's fabric
payload holds less than a row + its 32 B trailer (the combine) / a row (the dispatch) - they read the payload the mesh
opened with. MOE_BLOCK_SPLIT_ROWS=on opens the mesh at FABRIC_PAYLOAD_SPLIT (6208 B: half a 10240 B DeepSeek-V4.1 row
+ its trailer fits, the whole row does not) instead of 10880 B (tt/weighted_combine.fabric_payload).

What is this model's, on the new ops (ttnn/ttnn/bringup/moe_block_ttnn/CHANGELOG.md for the fork's side):
- expert numbering, routed weights in EXPERTS_IMPL's format laid out [N, K] (FlatLayoutOptions.weights_nk) - as the
  main adapter; the main block's weight cache files are read when the new flat plan lays the weights out the same
  (_reuse_main_cache), else the new layout is cached as <prefix>.moe_blk.<plan>.{w_gu,w_d}.tensorbin;
- FIX.15: the block's programs inside tt/cores.max_grid (set_max_grid);
- EXPERT_X_PIECES (P.59): FlatLayoutOptions.x_min_piece_bytes;
- the combine: Marko's int32 snap (mstaletovic/moe-block-int32-snap a7c1a9d78c0) at COMBINE_SNAP - exact, so
  order-free, up to (2^31 - 1) q = 65536 (the routed sums reach ~2^14.4 here: FIX.23); it replaces COMBINE_SPLIT's
  hi / lo fp32 sums (not ported);
- MESH_PROGRAMS (P.63, cached_slots): not ported - the new ops keep their per-core values in a DRAM args table and a
  cache hit rewrites only common args (common/args_table.hpp), which is what cached_slots bought;
- the shared expert at LoFi; NOT its bfloat8_b x / h (MoEDtypes.shared_activations) nor SE_PACK_PRECISE: the new
  moe_head has neither (its x and h stay bf16); NORM_INTO_MOE then gives x only (no xq twin);
- OWN_ROWS / FFN_FEED, LEAN_PY's MoE output, DECODER_SKIP=replay128's at_chunk: as the main adapter.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import importlib.util
import os
import time
from pathlib import Path

import torch
from loguru import logger

import ttnn

from . import ccl, combine_arena
from .ccl import dealloc
from .common import DRAM, TP_AXIS, cast
from .cores import max_grid, sub_cores
from .moe_block_main_adapter import _host_routed, _lean_out, x_min_piece_bytes
from .settings import settings

LINKS = 2  # links per direction
# the combine's snap q (int32 counts of q: exact up to (2^31 - 1) q = 65536; DeepSeek-V4.1's routed sums reach 21376,
# FIX.23 / DS41-235). The main block's fp32 snap used 2^-19 with hi / lo sums (COMBINE_SPLIT).
COMBINE_SNAP = 2.0**-15
FABRIC_PAYLOAD_SPLIT = 6208  # B: MOE_BLOCK_SPLIT_ROWS=on (half a 10240 B row + 32 B trailer fits; owner 2026-11-18)
WDTYPES = {"bfp4": "bf4", "bfp4_mse": "bf4", "bfp8": "bf8"}  # EXPERTS_IMPL -> the flat op's one weight format
_BLOCKS: dict = {}  # (id(mesh), chunk, x pieces) -> (mesh, MoEBlockResources, MoEBlock)


def added_size_words_slab(chunk, environ=None, mesh=None):
    """DSV41_RFP2_SIZE_WORDS_SLAB (default unset): the persistent words slab (MoEBlockConfig.words_slab_bytes, 2304 B a core) of the MoE
    block of a size DSV41_RFP2_FINAL_SIZES adds, so a third size's slab fits the mesh's L1_SMALL. The served B=4 boot (szs_b4 [M]) had
    128 B a bank left after three 2304 B slabs, and the APC's slots then ran out.
    Values: bytes a core (a multiple of 16), or "auto": the largest words_slab_used of the blocks already built on ``mesh`` (the main size
    and the lane, built before the added sizes: p7_inproc.size_build_order), rounded up to 16 B. DSV4.1's own use is not measured yet;
    the only figure in the tree is another model's (Kimi-K3: 1904 of 2304 B at 8x4 chunk 5120, moe_block_main/tt/moe_impl.py).
    A word set the slab cannot hold gets its own L1_SMALL tensor (the block logs it); the headroom check in pone_wire.build_backend then
    stops the boot if L1_SMALL is short. -> bytes, or None: the config's default (the main size always; the lane unless the next switch)
    DSV41_RFP2_LANE_WORDS_SLAB (default unset, same values; only with DSV41_RFP2_FINAL_SIZES): the 1024 lane's slab too ("auto": the
    main block's use; the lane's own use at B=8 is 1520 of 2304 B [M mp2_b8]): ~700 B a bank of L1_SMALL back for the third size.
    """
    env = os.environ if environ is None else environ
    added = {int(x) for x in env.get("DSV41_RFP2_FINAL_SIZES", "").split(",") if x.strip()}
    if not added:
        return None
    sizes = sorted({int(x) for x in env.get("PONE_P_SIZES", "").split(",") if x.strip()})
    lane = sizes[0] if len(sizes) > 1 else None
    if int(chunk) in added:
        name = "DSV41_RFP2_SIZE_WORDS_SLAB"
    elif lane is not None and int(chunk) == lane:
        name = "DSV41_RFP2_LANE_WORDS_SLAB"
    else:
        return None
    v = env.get(name, "").strip()
    if not v:
        return None
    if v == "auto":
        used = [u for c, (u, _cap) in words_slabs(mesh).items() if c not in added and c != int(chunk) and u > 0]
        return -(-max(used) // 16) * 16 if used else None
    b = int(v)
    if b <= 0 or b % 16:
        raise ValueError(f"{name}={v!r}: a positive multiple of 16 B (the words rows' alignment), or auto")
    return b


HEAD_LAYOUT_FIELDS = (  # (HeadLayout field, MoEBlockConfig field): the head planner's "like" constraint (headshare a3d4a063f6b)
    ("engine_rows", "head_engine_rows"),
    ("row_tiles_per_core", "head_row_tiles_per_core"),
    ("k_step_tiles", "head_k_step_tiles"),
    ("engine_columns", "head_engine_columns"),
)


def same_replicas(rc_a, rep_a, rc_b, rep_b) -> bool:
    """DSV41_RFP_P_RC: do two blocks route to the same replica slots (count and replica table)? Their head weights carry the replica
    LUT built from them (prepare_moe_head_weights(replica_lut=)), so only such blocks may share head weights"""
    if int(rc_a or 0) != int(rc_b or 0):
        return False
    if rep_a is rep_b:
        return True
    try:
        import numpy as np

        return bool(np.array_equal(np.asarray(rep_a), np.asarray(rep_b)))
    except Exception:  # noqa: BLE001 (incomparable tables: not shared)
        return False


def size_dram_alias(chunk, mesh_shape, epc, rc, topk, environ=None):
    """DSV41_RFP2_SIZE_ALIAS=1 (the DSV41_RFP2_FINAL_SIZES sizes) / DSV41_RFP2_LANE_ALIAS=1 (the lane; both default off): -> (rows
    capacity floor, DRAM share group) for this block's MoEBlockConfig, or None. Every P size's blocks join the main size's group with the
    main size's routed-rows floor, so the per-call DRAM scratch the C++ pool shares (the combine's y, the head's dispatch buffer xbuf:
    moe_block_resources.cpp shareable_dram_scratch) has one spec, and one copy serves every size (written by a call before that call
    reads it; blocks of different sizes never run at once: one P chunk at a time on CQ0). The main block joins as soon as any size
    aliases. The floor is the main chunk's worst case with this block's replica slots rc (DSV41_RFP_P_DRAM_SHARE's formula). ~27
    MiB/bank for the 3072 size [E: 44.9 for a 5120 block (s16_on4) scaled by the rows]"""
    env = os.environ if environ is None else environ
    sizes = sorted({int(x) for x in env.get("PONE_P_SIZES", "").split(",") if x.strip()})
    added = {int(x) for x in env.get("DSV41_RFP2_FINAL_SIZES", "").split(",") if x.strip()}
    if len(sizes) < 2 or not added:
        return None
    main, lane = sizes[-1], sizes[0]
    size_on = env.get("DSV41_RFP2_SIZE_ALIAS", "0") == "1"
    lane_on_ = env.get("DSV41_RFP2_LANE_ALIAS", "0") == "1"
    c = int(chunk)
    joins = (
        (c in added and size_on) or (c == lane and c not in added and lane_on_) or (c == main and (size_on or lane_on_))
    )
    if not joins:
        return None
    rows, cols = (int(v) for v in mesh_shape)
    chips = rows * cols
    e, tpc, k = int(epc) + int(rc), main // chips, int(topk)
    floor = -(-chips * tpc * min(k, e) // 32) * 32 + 32 * e
    return floor, main


def head_share_on(chunk, environ=None) -> bool:
    """DSV41_RFP2_SIZE_HEAD_SHARE=1 (default off) and ``chunk`` is a DSV41_RFP2_FINAL_SIZES size; or DSV41_RFP2_LANE_HEAD_SHARE=1 (default
    off, separate) and ``chunk`` is the 1024 lane (the smallest of PONE_P_SIZES when it names more than one size): the lane plans
    9x8 / 1 / 1 row chunk / K 10 and carries its own head weights (~24.8 MiB/bank [E]); on 5120's K 5 it shares them (~+1..2 ms a lane
    final [E])"""
    env = os.environ if environ is None else environ
    added = {int(x) for x in env.get("DSV41_RFP2_FINAL_SIZES", "").split(",") if x.strip()}
    if env.get("DSV41_RFP2_SIZE_HEAD_SHARE", "0") == "1" and int(chunk) in added:
        return True
    sizes = sorted({int(x) for x in env.get("PONE_P_SIZES", "").split(",") if x.strip()})
    lane = sizes[0] if len(sizes) > 1 else None
    return env.get("DSV41_RFP2_LANE_HEAD_SHARE", "0") == "1" and lane is not None and int(chunk) == lane


def head_share_layout(chunk, mesh, pieces, ring, environ=None, rc=0):
    """DSV41_RFP2_SIZE_HEAD_SHARE: {field: value} of the main size's planned head layout (the largest block already built on ``mesh``
    with the same x pieces and ring source, larger than ``chunk``: P builds the main size first, p7_inproc.size_build_order), for an added
    size's MoEBlockConfig. With it the 3072 head plans 9x8 / 1 row tile / 3 row chunks / K 5 (5120's K step, not its own 10), its
    _head_key equals the main block's and at_chunk shares the main block's prepared head weights (~24.8 MiB/bank [E]). None when off,
    when no main block is built, or when the main block plans no head layout. ``rc`` (DSV41_RFP_P_RC: the block's replica slots): only a
    main block with the same replica slots counts (its head weights carry the replica LUT, prepare_moe_head_weights(replica_lut=)); the
    blocks' key holds rc as its 5th element on stacks with replica slots"""
    if not head_share_on(chunk, environ):
        return None
    mains = [
        (k[1], v)
        for k, v in list(_BLOCKS.items())
        if v[0] is mesh
        and k[2] == pieces
        and k[3] == ring
        and int(k[1]) > int(chunk)
        and (int(k[4]) if len(k) > 4 else 0) == int(rc)
    ]
    if not mains:
        return None
    _c, (_m, _res, blk) = max(mains, key=lambda x: x[0])
    mb = _mb() if hasattr(_mb(), "plan_moe_head") else ttnn.experimental.moe_block
    fit = mb.plan_moe_head(blk.resources, blk.dtypes, blk.accumulators)
    if not fit or not len(fit.planned):
        return None
    lay = fit.planned[0].layout
    return {cf: int(getattr(lay, lf)) for lf, cf in HEAD_LAYOUT_FIELDS}


def apply_head_layout(cfg, like) -> bool:
    """set the head planner's layout constraint on ``cfg`` (MoEBlockConfig); False (and nothing set) on libs without the fields, so a
    stock build runs as before and at_chunk keeps the size's own head weights"""
    if not all(hasattr(cfg, cf) for _lf, cf in HEAD_LAYOUT_FIELDS):
        logger.warning(
            "DSV41_RFP2_SIZE_HEAD_SHARE: this ttnn build has no MoEBlockConfig.head_* fields (headshare libs): own head weights"
        )
        return False
    for cf, v in like.items():
        setattr(cfg, cf, int(v))
    logger.info(f"MOE_BLOCK_V2 chunk={cfg.chunk_tokens}: head layout constrained to the main size's {like}")
    return True


def words_slabs(mesh=None) -> dict:
    """{chunk: (words_slab_used, words_slab_capacity)} of the MoE blocks built (on ``mesh``; None: any), bytes a core"""
    out = {}
    for key, (m, res, _blk) in list(_BLOCKS.items()):
        if mesh is not None and m is not mesh:
            continue
        try:
            out[int(key[1])] = (int(res.words_slab_used), int(res.words_slab_capacity))
        except Exception:  # noqa: BLE001 (a resources object without the properties)
            pass
    return out


_INPUTS: dict = {}  # (id(mesh), chunk) -> (mesh, x bf16): NORM_INTO_MOE's input buffer
_FEED: dict = {}  # (id(mesh), chunk) -> (mesh, x bf16): FFN_FEED's head input (P.36)
_REUSE: dict = {}  # (new plan facts, old plan facts) -> bool
_FW = None
# the new flat plan's facts the routed weights' layout depends on (flat_routed_expert_weights.flat_weight_regions /
# bank_sharded; Marko's TtK3MoEBlockFfn._ROUTED_PACKING), and the main block's (moe_block_main) name for each
_ROUTED_PACKING = {
    "dram_banks": "banks",
    "gate_up_weight_slots": "n_rd",
    "column_groups_per_weight_slot": "rg",
    "gate_up_pairs_per_core": "np",
    "units_per_core": "nu",
    "gate_up_k_blocks": "nk_gu",
    "down_core_count": "nd",
    "down_columns_per_core": "pcds",
    "down_first_columns": "col0s",
    "down_weight_region_tiles": "wd_rot_tiles",
}
# the plan dict keys FlatLayoutOptions.ring_source added (pone share; flat_routed_expert_nanobind.cpp as_dict)
_RING_PLAN_KEYS = ("ring_source", "gate_up_core_pairs", "ring_w2_rows_per_expert", "ring_bank_rows_per_expert")


def _mb():
    return ttnn.bringup.moe_block


def _l1_largest_free(mesh) -> int:
    """the largest free L1 block a bank (what the combine's auto arena is sized from)"""
    return int(ttnn.get_memory_view(mesh, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank)


def _flat_weights_module():
    """The fork's flat op Python weight prep (ttnn/ttnn/bringup/moe_block_ttnn/flat_routed_expert/
    flat_routed_expert_weights.py: weights_nk)."""
    global _FW
    if _FW is None:
        path = Path(ttnn.__file__).parent / "bringup/moe_block_ttnn/flat_routed_expert/flat_routed_expert_weights.py"
        spec = importlib.util.spec_from_file_location("moe_block_ttnn_flat_weights", path)
        _FW = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_FW)
    return _FW


@contextlib.contextmanager
def _fork_ops():
    """MoEBlock (models/demos/moe_block) takes its ops from ttnn.experimental.moe_block in its constructor (self.mb):
    point that name at the fork while one is built, so every plan and call of the block is the fork's."""
    exp = ttnn.experimental
    had = hasattr(exp, "moe_block")
    old = getattr(exp, "moe_block", None)
    exp.moe_block = _mb()
    try:
        yield
    finally:
        if had:
            exp.moe_block = old
        else:
            delattr(exp, "moe_block")


def block_dims(cfg):
    """(MoEModelDims, flat activation name) of DeepSeek-V4.1-Flash: sqrt(softplus) scores, top-k over all experts x
    route_scale, clamped SwiGLU (limit swiglu_limit) for the routed and the shared expert."""
    mb = _mb()
    assert float(cfg.swiglu_limit) == 10.0, f"the flat op's clamped_silu bakes limit 10, got {cfg.swiglu_limit}"
    act = mb.ExpertActivation(kind=mb.ExpertActivationKind.ClampedSilu, limit=float(cfg.swiglu_limit))
    dims = mb.MoEModelDims(
        num_experts=int(cfg.n_experts),
        top_k=int(cfg.topk_experts),
        emb_dim=int(cfg.dim),
        routed_expert_hidden_dim=int(cfg.inter),
        routed_expert_activation=act,
        router=mb.RouterSpec(score_func=mb.RouterScoreFunc.SqrtSoftplus, route_scale=float(cfg.route_scale)),
        shared_expert_hidden_dim=int(cfg.inter),
        shared_expert_activation=act,
    )
    return dims, "clamped_silu"


def block_dtypes():
    """MoEDtypes: routed weights in EXPERTS_IMPL's format, the shared expert at LoFi (D5; its weights bfloat8_b, the
    default). The new head has no bfloat8_b activations (shared_activations) or pack_precise."""
    impl = settings.get("EXPERTS_IMPL")
    assert (
        impl in WDTYPES
    ), f"MOE_BLOCK_SRC=block: EXPERTS_IMPL={impl} (the flat op takes one weight format: bfp8, bfp4*)"
    d = _mb().MoEDtypes()
    d.routed_weights = ttnn.bfloat8_b if WDTYPES[impl] == "bf8" else ttnn.bfloat4_b
    d.shared_fidelity = ttnn.MathFidelity.LoFi
    return d


def _apply_core_cap(mesh) -> None:
    """FIX.15 (MAX_WORKER_CORES): the block's programs inside tt/cores.max_grid (once a process, before any plan)."""
    g = max_grid(mesh)
    _mb().set_max_grid(*((int(g.x), int(g.y)) if g is not None else (0, 0)))


def _head_key(blk) -> tuple:
    """What prepare_moe_head_weights' layout depends on for a block (kimi_k3 moe_block_ffn._packing's head key): the
    planned head layout's engine columns / rows, row tiles a core, K step, and the shared expert's weight dtype."""
    mb = _mb() if hasattr(_mb(), "plan_moe_head") else ttnn.experimental.moe_block
    fit = mb.plan_moe_head(blk.resources, blk.dtypes, blk.accumulators)
    assert fit.ok and len(fit.planned), f"the head does not plan: {fit.reason}"
    lay = fit.planned[0].layout
    return (
        lay.engine_columns,
        lay.engine_rows,
        lay.row_tiles_per_core,
        lay.k_step_tiles,
        str(blk.dtypes.shared_weights),
    )


def _packing(lay: dict) -> tuple:
    return tuple((k, repr(lay.get(k))) for k in _ROUTED_PACKING)


class _ForkMoEBlock:
    """models.demos.moe_block.tt.moe_block.MoEBlock built on the fork's ops (_fork_ops)."""

    def __new__(cls, *args, **kwargs):
        from models.demos.moe_block.tt.moe_block import MoEBlock

        with _fork_ops():
            return MoEBlock(*args, **kwargs)


def _rc_chunk_ok(chunk) -> bool:
    """DSV41_RFP_P_RC_CHUNKS="5120,..": only these P chunk sizes route to the replicas (unset: every chunk)"""
    rc_chunks = os.environ.get("DSV41_RFP_P_RC_CHUNKS", "")
    return not rc_chunks or str(int(chunk)) in rc_chunks.split(",")


class TtMoEBlockV2Layer:
    """One layer's MoE on the shared MoE block: __call__(ffn_norm x) -> the MoE output."""

    def __init__(
        self, mesh, ck, cfg, layer: int, chunk: int, cache_dir=None, own_rows: bool = False, shared: dict | None = None
    ):
        from .moe_block_adapter import expert_permutation

        assert settings.get("MOE_HEAD") == "fused", "MOE_BLOCK_SRC=block: the block's head is fused (MOE_HEAD=fused)"
        assert settings.get("EXPERTS_PRECISION") == "glm", (
            "MOE_IMPL=block runs EXPERTS_PRECISION=glm only (owner decision D8, 2026-10-27): set "
            "DS41_EXPERTS_PRECISION=glm or DS41_MOE_IMPL=flat"
        )
        self.mesh, self.ck, self.cfg = mesh, ck, cfg
        self.layer, self.chunk = int(layer), int(chunk)
        self.own_rows = bool(own_rows)
        self.fold = ccl.glue_fold()
        self.cache_dir = cache_dir
        self.dims, self.act = block_dims(cfg)
        self.dtypes = block_dtypes()
        rows, cols = tuple(mesh.shape)
        self.epc = int(cfg.n_experts) // (rows * cols)
        self.perm = expert_permutation(rows, cols, self.epc)
        # (pone share, D5: DS41_EXPERTS_SRC=rel7 - weight_source.experts(layer)) rel7's resident routed experts read in place:
        # its ring-40 bfp4 tensors (FlatLayoutOptions.ring_source), P's router rows in rel7's placement order (perm: block
        # expert b = the checkpoint expert rel7 holds at chip b // epc, slot b % epc); P loads no routed copy of its own
        self.ring = 0
        # (rf-pstep, DSV41_RFP_P_RC=1, default off) decode's expert replicas (DSV41_MOE_RC) in P: the layer's 12 + R slot
        # tensors read in place, the head routing about half of a replicated expert's picks to its copy (tt/p_rc.py)
        self.rc, self.rc_rep = 0, None
        # (DSV41_RFP_P_RC_CHUNKS="5120,..": only these P chunk sizes route to the replicas - each (chunk, R) pair is its own block
        # and its persistent words take an L1_SMALL slab: at B=16 (R on 18 layers) the 1024 lane's R=1 block does not fit)
        if (
            shared is not None
            and os.environ.get("DSV41_RFP_P_RC") == "1"
            and _rc_chunk_ok(chunk)
            and int(shared.get("rc", 0) or 0) > 0
        ):
            self.rc, self.rc_rep = int(shared["rc"]), shared["rc_rep"]
        self.slots = self.epc + self.rc
        if shared is not None:
            self.ring = int(shared.get("ring", 40 if shared.get("layout") == "ring40" else 0))
            assert (
                self.ring == 40
            ), f"MOE_BLOCK_V2 layer={layer}: shared experts in layout {shared.get('layout')} ring {self.ring}"
            perm = shared.get("perm")
            assert perm is not None and sorted(int(p) for p in perm) == list(
                range(int(cfg.n_experts))
            ), f"MOE_BLOCK_V2 layer={layer}: shared experts need perm, a permutation of the {cfg.n_experts} experts"
            self.perm = torch.as_tensor([int(p) for p in perm], dtype=torch.long)
            assert self.dtypes.routed_weights == ttnn.bfloat4_b, "shared experts: rel7's tensors are bfloat4_b"
        _apply_core_cap(mesh)
        t0 = time.time()
        blk = self.block()
        if shared is not None:
            self.lay = self._plan(blk)
            self.gidx = self._expert_ids()
            self.w_gu, self.w_d = shared["w0_w1"], shared["w2"]
            self.shared_fmt = shared.get("fmt", "?")
        else:
            self.gidx, self.w_gu, self.w_d = self._routed(blk)
        self.head_w = None  # (the head's weights: at the layer's first call)
        logger.info(
            f"MOE_BLOCK_V2 layer={layer} experts={cfg.n_experts} ({self.epc} a chip) chunk={chunk} "
            f"experts_impl={settings.get('EXPERTS_IMPL')} own_rows={self.own_rows} cap={_mb().max_grid()} "
            f"routed weights {time.time() - t0:.1f} s"
            + (f" (rel7's ring-{self.ring} tensors in place, {self.shared_fmt})" if self.ring else "")
        )

    # ------------------------------------------------------------------ the block (one a mesh and chunk)
    def block(self):
        key = (id(self.mesh), self.chunk, x_min_piece_bytes(), self.ring, self.rc)
        hit = _BLOCKS.get(key)
        if hit is None or hit[0] is not self.mesh:
            mb = _mb()
            cfg = mb.MoEBlockConfig(chunk_tokens=self.chunk, num_links=LINKS, persist_l1_small=True)
            cfg.combine_snap = COMBINE_SNAP
            cfg.replica_slots = self.rc
            # (rf-pstep, DSV41_RFP_P_DRAM_SHARE=1, default off) one chunk's blocks with and without replica slots (B=16: RC on
            # 18 of 40 layers) plan the same routed rows (the worst case with decode's R) and share their DRAM scratch (the
            # combine's y, the head's dispatch buffer): one block's worth instead of two (s16_on4: +44.9 MiB/bank)
            if os.environ.get("DSV41_RFP_P_DRAM_SHARE") == "1":
                rows, cols = tuple(self.mesh.shape)
                chips = rows * cols
                R = 0
                if os.environ.get("DSV41_RFP_P_RC") == "1" and _rc_chunk_ok(self.chunk):
                    R = int(os.environ.get("DSV41_MOE_RC", "0") or 0)
                epc, tpc, k = self.epc + R, int(self.chunk) // chips, int(self.cfg.topk_experts)
                cfg.rows_capacity_floor = -(-chips * tpc * min(k, epc) // 32) * 32 + 32 * epc
                cfg.dram_share_group = int(self.chunk)
            alias = size_dram_alias(self.chunk, tuple(self.mesh.shape), self.epc, self.rc, int(self.cfg.topk_experts))
            if (
                alias is not None
            ):  # (DSV41_RFP2_SIZE_ALIAS / LANE_ALIAS: the per-call DRAM scratch of every P size, one copy)
                cfg.rows_capacity_floor, cfg.dram_share_group = alias
                logger.info(
                    f"MOE_BLOCK_V2 chunk={self.chunk}: DRAM scratch group {alias[1]}, rows capacity floor {alias[0]} (DSV41_RFP2_SIZE_ALIAS)"
                )
            slab = added_size_words_slab(self.chunk, mesh=self.mesh)
            if (
                slab is not None
            ):  # (DSV41_RFP2_SIZE_WORDS_SLAB: an added P size's persistent words slab, trimmed; L1_SMALL is full)
                cfg.words_slab_bytes = slab
            like = head_share_layout(self.chunk, self.mesh, key[2], self.ring, rc=self.rc)
            if (
                like is not None
            ):  # (DSV41_RFP2_SIZE_HEAD_SHARE: the main size's head layout, so at_chunk shares its head weights)
                apply_head_layout(cfg, like)
            t0 = time.time()
            pin = combine_arena.pin_from_env()
            res = mb.MoEBlockResources(self.mesh, self.dims, cfg, self.dtypes)
            kw = {}
            if pin is not None:
                kw["combine"] = mb.CombineConfig()
                kw["combine"].arena_bytes = pin
                # (the LFB the C++ auto rule would size the arena from: read where moe_block_plan reads it)
                lfb = _l1_largest_free(self.mesh)
            try:
                blk = _ForkMoEBlock(
                    self.mesh,
                    res,
                    dtypes=self.dtypes,
                    max_tokens_per_expert=max(self.chunk, 256),
                    # (pone share: ring_source = rel7's ring tensors read in place, [K, N] tiles: no weights_nk)
                    layout=mb.FlatLayoutOptions(
                        weights_nk=not self.ring, x_min_piece_bytes=x_min_piece_bytes(), ring_source=self.ring
                    ),
                    **kw,
                )
            except RuntimeError as ex:
                if pin is None:
                    raise
                raise RuntimeError(
                    f"{combine_arena.FLAG}={pin}: the MoE block does not plan at chunk {self.chunk} with this pin "
                    f"(LFB {lfb} B, auto would plan {combine_arena.auto_arena_bytes(lfb)} B): {ex}"
                ) from ex
            if pin is not None:
                self._check_arena_pin(blk, pin, lfb)
            logger.info(
                f"MOE_BLOCK_V2 chunk={self.chunk}: built in {time.time() - t0:.1f} s, accumulators "
                f"{blk.accumulators}, {blk.splits} splits, head row blocks {blk.row_blocks}, pad rows {blk.pad_rows}, "
                f"arena {blk.arena_spec.memory_config.shard_spec.shape[0] * 64 >> 10} KB a core, fabric payload "
                f"{res.fabric_max_payload_bytes() if hasattr(res, 'fabric_max_payload_bytes') else '?'} B, "
                f"flat layout {blk.expert_kw['layout']}"
            )
            hit = _BLOCKS[key] = (self.mesh, res, blk)
        return hit[2]

    def _check_arena_pin(self, blk, pin: int, lfb: int) -> None:
        """DSV41_RFP2_ARENA_BYTES at this chunk's build: raise unless the pin fits the LFB the auto rule sees and holds
        the chunk's worst-case routed rows in one call (combine_arena.check_pin); warn when the accumulators' rings
        differ from what the auto arena would give."""
        rows, cols = tuple(self.mesh.shape)
        N, W, A = rows * cols, int(self.cfg.dim), int(blk.accumulators)
        static = int(blk.plan.l1.head_cb_floor)
        r = combine_arena.check_pin(
            pin, lfb=lfb, static_cb_bytes=static, N=N, chunk=self.chunk, W=W, A=A, splits=int(blk.splits)
        )
        S = self.chunk // N
        got, auto = combine_arena.plan(N, S, W, A, pin), combine_arena.plan(N, S, W, A, r["auto"])
        logger.info(
            f"{combine_arena.FLAG}={pin} chunk={self.chunk}: spec {combine_arena.spec_bytes(pin)} B a bank (auto "
            f"{r['auto']} / {combine_arena.spec_bytes(r['auto'])} B at LFB {lfb} B, {r['auto'] - pin} B saved), worst "
            f"case {r['need']['bytes']} B ({r['margin']} B margin); accumulator rings {got} (auto {auto})"
        )
        if got and auto and (got["D"], got["local"]) != (auto["D"], auto["local"]):
            logger.warning(
                f"{combine_arena.FLAG}={pin} chunk={self.chunk}: the accumulators' rings differ from the auto arena's "
                f"(D {got['D']} local ring {got['local']} slots vs D {auto['D']} local ring {auto['local']}): "
                f"perf may differ from the unpinned plan"
            )

    # ------------------------------------------------------------------ weights
    def _plan(self, blk) -> dict:
        """The flat routed-expert plan's layout facts (as_dict) the block's routed experts are laid out for."""
        kw = blk.expert_kw
        return (
            _mb()
            .flat_routed_expert_plan(
                self.mesh,
                int(self.cfg.dim),
                int(self.cfg.inter),
                self.slots,
                self.slots * (int(self.cfg.n_experts) // self.epc),
                kw["max_tokens_per_expert"],
                weights_bf8=self.dtypes.routed_weights == ttnn.bfloat8_b,
                pin=1,
                layout=kw["layout"],
            )
            .as_dict()
        )

    def _prefix(self):
        if self.cache_dir is None:
            return None
        from .experts import expert_cache_prefix

        return expert_cache_prefix(
            self.cache_dir, self.ck, self.layer, settings.get("EXPERTS_IMPL"), self.mesh, self.cfg.n_experts
        )

    def _cache_paths(self, lay):
        prefix = self._prefix()
        if prefix is None:
            return None
        # (pone int2: the plan keys the share track's ring_source added are left out of the key when ring_source is off,
        # so the default (own layout) path keeps pone-int1's cache files instead of rebuilding every layer from the
        # checkpoint; ring mode reads rel7's tensors and caches nothing)
        items = lay.items() if lay.get("ring_source") else [(k, v) for k, v in lay.items() if k not in _RING_PLAN_KEYS]
        key = hashlib.sha1(repr((sorted(items), "nk", str(self.dtypes.routed_weights))).encode()).hexdigest()[:12]
        return {n: Path(f"{prefix}.moe_blk.{key}.{n}.tensorbin") for n in ("w_gu", "w_d")}

    def _main_cache_paths(self, blk, lay):
        """The main block's (MOE_BLOCK_SRC=main) cache files of this layer when its flat plan lays the routed weights
        out as this block's does (the same facts, renamed - flat_weight_regions / bank_sharded are the same code but
        for the names and the main plan's slot sub-groups), else None. The main plan is the one
        moe_block_main_adapter._plan makes: the same cap, capacity, weights_nk and x pieces."""
        prefix = self._prefix()
        if prefix is None:
            return None
        main = ttnn.bringup.moe_block_main
        g = max_grid(self.mesh)
        main.set_max_grid(*((int(g.x), int(g.y)) if g is not None else (0, 0)))
        old = main.flat_routed_expert_plan(
            self.mesh,
            int(self.cfg.dim),
            int(self.cfg.inter),
            self.epc,
            int(self.cfg.n_experts),
            blk.expert_kw["max_tokens_per_expert"],
            weights_bf8=self.dtypes.routed_weights == ttnn.bfloat8_b,
            pin=1,
            layout=main.FlatLayoutOptions(weights_nk=True, x_min_piece_bytes=x_min_piece_bytes()),
        ).as_dict()
        rk = (_packing(lay), tuple(sorted((k, repr(v)) for k, v in old.items())))
        same = _REUSE.get(rk)
        if same is None:
            same = all(repr(lay.get(n)) == repr(old.get(o)) for n, o in _ROUTED_PACKING.items()) and int(
                old.get("n_rd_sg", 0)
            ) >= int(old.get("n_rd", 1))
            _REUSE[rk] = same
            logger.info(
                f"MOE_BLOCK_V2: the main block's routed weight layout is {'the same' if same else 'another'} "
                f"({ {n: lay.get(n) for n in _ROUTED_PACKING} } vs { {o: old.get(o) for o in _ROUTED_PACKING.values()} }, "
                f"n_rd_sg {old.get('n_rd_sg')})"
            )
        if not same:
            return None
        key = hashlib.sha1(repr((sorted(old.items()), "nk", str(self.dtypes.routed_weights))).encode()).hexdigest()[:12]
        return {n: Path(f"{prefix}.moe_main.{key}.{n}.tensorbin") for n in ("w_gu", "w_d")}

    def _expert_ids(self):
        """The block's expert ids: chip k holds [k epc, (k + 1) epc) (device order)."""
        rows, cols = tuple(self.mesh.shape)
        gids = torch.arange(rows * cols * self.slots, dtype=torch.int32).reshape(rows * cols, 1, self.slots)
        return ttnn.from_torch(
            gids,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            memory_config=DRAM,
            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0),
        )

    def _routed(self, blk):
        """(gidx, w_gu, w_d): the routed experts in the flat plan's bank layout ([N, K] tiles), from the weight cache
        (this block's, else the main block's when laid out the same) or the checkpoint."""
        fw = _flat_weights_module()
        lay = self.lay = self._plan(blk)
        gidx = self._expert_ids()
        paths = self._cache_paths(lay)
        if paths is not None:
            for label, cand in (("", paths), (" (the main block's files)", self._main_cache_paths(blk, lay))):
                if cand is not None and all(p.exists() for p in cand.values()):
                    t0 = time.time()
                    from models.demos.common.bringup.testing import weights as device_weights

                    # F281: through the resident runner's device-weight registry (a rebuilt model keeps these files' copies;
                    # outside the runner: ttnn.load_tensor as before)
                    w = {k: device_weights.load_tensor(p, self.mesh) for k, p in cand.items()}
                    logger.info(
                        f"MOE_BLOCK_V2 layer={self.layer} routed weights cache hit{label} {time.time() - t0:.1f} s"
                    )
                    return gidx, w["w_gu"], w["w_d"]
        t0 = time.time()
        flat_w, stats = _host_routed(self.ck, self.layer, self.mesh, self.cfg)
        t1 = time.time()
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:  # (torch's copies release the GIL: a chip's experts a task)
            packed = list(pool.map(lambda W_l: fw.flat_weight_regions(W_l, lay, nk=True), flat_w))
        del flat_w
        t2 = time.time()
        dtype, banks = self.dtypes.routed_weights, lay["dram_banks"]
        w_gu = fw.bank_sharded([p[0] for p in packed], banks, dtype, self.mesh)
        w_d = fw.bank_sharded([p[1] for p in packed], banks, dtype, self.mesh)
        del packed
        t3 = time.time()
        if paths is not None:
            for k, t in (("w_gu", w_gu), ("w_d", w_d)):
                tmp = paths[k].with_name(paths[k].name.replace(".tensorbin", f".tmp{os.getpid()}.tensorbin"))
                tmp.parent.mkdir(parents=True, exist_ok=True)
                ttnn.dump_tensor(str(tmp), t)
                os.replace(tmp, paths[k])
        if stats is not None:
            logger.info(
                f"EXPERTS_BFP4 layer={self.layer} values_changed={stats['changed']}/{stats['total']} "
                f"({100 * stats['changed_frac']:.2f} %) worst_matrix_rel={stats['worst_rel']:.4g}"
            )
        logger.info(
            f"MOE_BLOCK_V2 layer={self.layer} routed weights: checkpoint {t1 - t0:.1f} s, pack {t2 - t1:.1f} s, "
            f"upload {t3 - t2:.1f} s, cache write {time.time() - t3:.1f} s ({'cached' if paths else 'no cache'})"
        )
        return gidx, w_gu, w_d

    def _head_weights(self, blk):
        if self.head_w is None:
            p = f"layers.{self.layer}.ffn."
            w = self.ck.get(p + "gate.weight")
            assert w.dtype == torch.bfloat16, f"router weight stored as {w.dtype}, expected bf16"
            b = self.ck.weight(p + "gate.bias", torch.float32)
            s = {k: self.ck.weight(f"{p}shared_experts.{k}.weight", torch.float32) for k in ("w1", "w3", "w2")}
            host = lambda t: ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32)  # noqa: E731
            lut = None
            if self.rc:
                from . import p_rc

                table = p_rc.lut(self.rc_rep, self.rc, [int(p) for p in self.perm])
                lut = ttnn.from_torch(torch.from_numpy(table.astype("int64")).to(torch.int32), dtype=ttnn.uint32)
            self.head_w = _mb().prepare_moe_head_weights(
                host(s["w1"]),
                host(s["w3"]),
                host(s["w2"]),
                None,
                host(w[self.perm]),
                host(b[self.perm]),
                resources=blk.resources,
                dtypes=blk.dtypes,
                accumulators=blk.accumulators,
                replica_lut=lut,
            )
        from models.demos.moe_block.tt.moe_block import MoEBlockWeights

        return MoEBlockWeights(head=self.head_w, expert_ids=self.gidx, gate_up=self.w_gu, down=self.w_d)

    # ------------------------------------------------------------------ the model's interface (TtMoEBlockLayer's)
    def input_buffers(self):
        """NORM_INTO_MOE=on (P.21): (x [1, 1, S/SP, H/TP] bf16, None) - a persistent buffer of the (mesh, chunk), pinned:
        ffn_norm writes x there. No xq: the new head reads bf16 x. Not with OWN_ROWS."""
        if self.own_rows:
            return None, None
        key = (id(self.mesh), self.chunk)
        bufs = _INPUTS.get(key)
        if bufs is None or bufs[0] is not self.mesh:
            rows, cols = tuple(self.mesh.shape)
            shape = [1, 1, self.chunk // rows, int(self.cfg.dim) // cols]
            x = ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            if id(x) not in ccl._KEEP:
                ccl.pin(self.mesh, x)
            bufs = _INPUTS[key] = (self.mesh, x)
        return bufs[1], None

    def _one_call(self, blk) -> bool:
        """The OWN_ROWS path's own forward: the chunk in one call (no splits, the head in one row block - its owner
        rows then in plain order - and no padding rows)."""
        return blk.splits == 1 and blk.row_blocks == 1 and not blk.pad_rows

    def can_feed(self) -> bool:
        """FFN_FEED (P.36): whether this layer's head input can come from the attn_residual pass (feed_buffer)."""
        hit = getattr(self, "_can_feed", None)
        if hit is None:
            hit = self._can_feed = bool(self.own_rows and self._one_call(self.block()))
        return hit

    def feed_buffer(self) -> ttnn.Tensor:
        """FFN_FEED (P.36): the head's persistent bf16 input [1, 1, S/SP, H/TP], one a (mesh, chunk), pinned."""
        key = (id(self.mesh), self.chunk)
        hit = _FEED.get(key)
        if hit is None or hit[0] is not self.mesh:
            rows, cols = tuple(self.mesh.shape)
            shape = [1, 1, self.chunk // rows, int(self.cfg.dim) // cols]
            x = ttnn.allocate_tensor_on_device(
                ttnn.Shape(shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG
            )
            ccl.pin(self.mesh, x)
            hit = _FEED[key] = (self.mesh, x)
        return hit[1]

    def at_chunk(self, chunk: int) -> "TtMoEBlockV2Layer":
        """This layer at another chunk (DECODER_SKIP=replay128, P.31): the (mesh, chunk)'s own block, the routed
        weights shared when its flat plan lays them out as this one's, else laid out for it."""
        out = copy.copy(self)
        out.chunk = int(chunk)
        out.head_w = None
        if out.rc and not _rc_chunk_ok(chunk):  # (DSV41_RFP_P_RC_CHUNKS: this chunk routes home only)
            out.rc, out.rc_rep = 0, None
            out.slots = out.epc
            # (the expert ids follow the slot count: chip k's ids [k slots, (k + 1) slots) - the 12 + R ids of the copied instance
            # would point the flat expert's schedule at other experts' counts)
            out.gidx = out._expert_ids()
        out._can_feed = None
        blk = out.block()
        # pone M1: the prepared head (router + shared expert) is shared when both blocks plan the head's weights in the
        # same layout (matmul cores, row tiles, K step, the shared expert's dtype: kimi_k3 moe_block_ffn._packing's head key);
        # else this chunk prepares its own at its first call (the replay128 path's behaviour)
        try:
            k_main, k_out = _head_key(self.block()), _head_key(blk)
            # (DSV41_RFP_P_RC: the head weights hold the replica LUT built from (rc, rc_rep); share only between blocks with the same)
            same_rc = same_replicas(out.rc, out.rc_rep, self.rc, self.rc_rep)
            if k_main == k_out and not same_rc:
                logger.info(
                    f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: head layout equal but replica slots {out.rc} vs chunk "
                    f"{self.chunk}'s {self.rc}: own head weights"
                )
            elif k_main == k_out:
                if self.head_w is None:  # (the main block's head, prepared now: it is lazily made at the first call)
                    self._head_weights(self.block())
                out.head_w = self.head_w
                logger.info(
                    f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: head weights shared with chunk {self.chunk} "
                    f"(replica slots {self.rc})"
                )
            else:
                logger.info(
                    f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: another head layout ({k_out} vs chunk "
                    f"{self.chunk}'s {k_main}): own head weights"
                )
        except Exception as e:  # noqa: BLE001 (no head plan to compare: prepare as before)
            logger.info(f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: head key unavailable ({e}); own head weights")
        if self.ring:  # (rel7's tensors: the same at every chunk)
            out.lay = out._plan(blk)
            logger.info(
                f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: rel7's ring tensors shared with chunk {self.chunk}"
            )
        elif _packing(self.lay) == _packing(out._plan(blk)):
            logger.info(f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: routed weights shared with chunk {self.chunk}")
        else:
            import os

            from . import weight_share as WS

            if WS.mode() == "reuse" and os.environ.get("PONE_P_SIZES_ALLOW_COPY", "0") != "1":
                raise RuntimeError(
                    f"pone M1: layer {self.layer}'s routed experts at chunk {chunk} need another flat plan than chunk "
                    f"{self.chunk} ({_packing(out._plan(blk))} vs {_packing(self.lay)}): a second copy of the experts "
                    "(PONE_P_SIZES_ALLOW_COPY=1 to accept it)"
                )
            logger.info(f"MOE_BLOCK_V2 layer={self.layer} chunk={chunk}: another flat plan - its own routed weights")
            out.gidx, out.w_gu, out.w_d = out._routed(blk)
        return out

    def __call__(self, x: ttnn.Tensor, xq_ready: bool = False, fed: bool = False) -> ttnn.Tensor:
        """x: ffn_norm's output (the column split [1, 1, S/SP, H/TP]; OWN_ROWS: [1, 1, S/(SP TP), H]) -> the MoE
        output, same rows. xq_ready: never (input_buffers gives no xq). fed (FFN_FEED=on, P.36): the attn_residual pass
        wrote the head's input into feed_buffer()."""
        assert x.layout == ttnn.TILE_LAYOUT
        assert not xq_ready, "MOE_BLOCK_SRC=block: the head takes no xq"
        blk = self.block()
        weights = self._head_weights(blk)
        xb = cast(x, ttnn.bfloat16)
        if not self.own_rows:
            assert not fed, "FFN_FEED: the feed is the OWN_ROWS path's"
            y = blk(xb, weights)
        else:
            y = self._own_rows(blk, xb, weights, fed=fed)
        if xb is not x:
            dealloc(xb)
        if not self.fold:
            y32 = ttnn.typecast(y, ttnn.float32, memory_config=DRAM)
            dealloc(y)
            y = y32
        return y

    def _own_rows(self, blk, x_own, weights, fed: bool = False):
        """OWN_ROWS: x [1, 1, S/(SP TP), H] -> one TP all-to-all into [1, 1, S/SP, H/TP] -> head, dispatch, experts +
        combine -> the combine's owner rows [S/(SP TP), H] (row-major) tilized + the shared expert's owner rows (the
        local tail: no all-to-all back). fed (FFN_FEED=on): no all-to-all, the head reads feed_buffer()."""
        mb = _mb()
        if not self._one_call(blk):  # (splits / row blocks / padding: the block's own forward and its tail)
            assert not fed, "FFN_FEED: can_feed() refuses the block's own forward"
            xc = ttnn.experimental.all_to_all_async_generic(
                x_own, in_dim=2, out_dim=3, num_links=2, memory_config=DRAM, cluster_axis=TP_AXIS
            )
            y = blk(xc, weights)
            dealloc(xc)
            out = ttnn.experimental.all_to_all_async_generic(
                y, in_dim=3, out_dim=2, num_links=2, memory_config=DRAM, cluster_axis=TP_AXIS
            )
            dealloc(y)
            return out
        if fed:
            x = self.feed_buffer()
        else:
            x = ttnn.experimental.all_to_all_async_generic(
                x_own, in_dim=2, out_dim=3, num_links=2, memory_config=DRAM, cluster_axis=TP_AXIS
            )
        arena = ttnn.allocate_tensor_on_device(blk.arena_spec, self.mesh)
        head = mb.moe_head(
            x, weights.head, resources=blk.resources, dtypes=blk.dtypes, accumulators=blk.accumulators, arena=arena
        )
        if not fed:  # (the feed buffer is persistent)
            dealloc(x)
        dispatched = mb.sparse_dispatch_2d(head.dispatch_buffer, head.route_words, blk.resources, arena=arena)
        y_own = mb.routed_experts_combine(
            dispatched,
            head.counts,
            head.regions,
            head.token_index,
            head.table,
            head.plan,
            weights.expert_ids,
            weights.gate_up,
            weights.down,
            blk.resources,
            arena=arena,
            **blk.expert_kw,
        )
        ttnn.deallocate(arena)
        se = head.shared_expert_output
        assert tuple(y_own.shape)[-2:] == tuple(x_own.shape)[-2:] and tuple(se.shape)[-2:] == tuple(x_own.shape)[-2:], (
            f"MOE_BLOCK_SRC=block OWN_ROWS: owner rows y {tuple(y_own.shape)}, shared {tuple(se.shape)}, x "
            f"{tuple(x_own.shape)}"
        )
        fused = _tail_local(
            self.mesh, y_own, se, x_own
        )  # (DSV41_RFP2_TAIL_LOCAL: tilize + add in one program; None: off)
        if fused is not None:
            return fused
        yt = ttnn.to_layout(y_own, ttnn.TILE_LAYOUT, memory_config=DRAM)  # (y_own, se: the block's, kept)
        if len(yt.shape) != len(x_own.shape):
            yt = ttnn.reshape(yt, x_own.shape)
        if len(se.shape) != len(x_own.shape):
            se = ttnn.reshape(se, x_own.shape)
        ob = _lean_out(self.mesh, yt, se)  # (LEAN_PY=on, P.66: the load-time MoE output buffer)
        if ob is not None:
            ttnn.add(yt, se, memory_config=DRAM, output_tensor=ob, sub_core_grids=sub_cores(yt))  # (FIX.36: rule 18)
            dealloc(yt)
            return ob
        out = ttnn.add(yt, se, memory_config=DRAM, sub_core_grids=sub_cores(yt))
        dealloc(yt)
        return out


_TAIL: dict = {}  # DSV41_RFP2_TAIL_LOCAL: (id(mesh), S, H, geometry) -> (mesh, TailA2A, PreparedProgram)


def _tail_local(mesh, y_own, se, x_own):
    """DSV41_RFP2_TAIL_LOCAL=1 (rf-pstep2, default off): the OWN_ROWS tail's ttnn.to_layout(y_own, TILE) + ttnn.add(yt, se) as ONE
    program: models/demos/moe_block/tt/tail_a2a.TailA2A's local mode (tilize the combine's row-major owner rows and add the shared
    expert's tiles on the same workers; equal to the stock pair bit for bit: rf-pstep2 sim/sim_tail_local.py). Prepared once per
    geometry and dispatched with the tensors' addresses patched (no per-address descriptor). The output: LEAN_PY's load-time buffer
    when it exists, else a new tensor. None: off, or a shape the fused tail does not take (the stock pair runs)."""
    if os.environ.get("DSV41_RFP2_TAIL_LOCAL", "0") != "1":
        return None
    if y_own.layout != ttnn.ROW_MAJOR_LAYOUT or y_own.dtype != ttnn.bfloat16 or se.dtype != ttnn.bfloat16:
        return None
    S, H = int(y_own.shape[-2]), int(y_own.shape[-1])
    if tuple(se.shape)[-2:] != (S, H) or S % 32 or H % 32:
        return None
    from models.demos.moe_block.tt.tail_a2a import TailA2A

    from .p_trace_set import capturing

    shape = list(x_own.shape) if len(x_own.shape) == 4 else [1, 1, S, H]
    import types

    probe = ttnn.Shape([1, 1, S, H])
    # (LEAN_PY's load-time output for the stock pair's yt spec: _lean_out reads only its shape and dtype)
    out = _lean_out(mesh, types.SimpleNamespace(shape=probe, dtype=ttnn.bfloat16), se)
    key = (id(mesh), S, H, repr(y_own.memory_config()), repr(se.memory_config()), se.layout)
    hit = _TAIL.get(key)
    if hit is None or hit[0] is not mesh:
        if capturing():
            return None
        G = int(tuple(mesh.shape)[1])
        mg = max_grid(mesh)
        tail = TailA2A(
            mesh,
            rows=S * G,
            H=H,
            topology=ttnn.Topology.Linear,
            num_links=1,
            local=True,
            max_grid=None if mg is None else (int(mg.x), int(mg.y)),
        )
        hit = _TAIL[key] = (mesh, tail, {})
    _, tail, pps = hit
    if out is None:
        out = ttnn.allocate_tensor_on_device(probe, ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, DRAM)
    io = tail.io(y_own, se, out)
    okey = (repr(out.memory_config()),)
    pp = pps.get(okey)
    if pp is None:
        if capturing():
            return None
        pp = pps[okey] = ttnn.bringup.prepare_program(tail.descriptor(y_own, se, out), io)
    ttnn.bringup.run_prepared(pp, io)
    return ttnn.reshape(out, shape) if list(out.shape) != shape else out


def build_moe_block_v2_layer(
    mesh, ck, cfg, layer: int, chunk: int, cache_dir=None, own_rows: bool = False, shared: dict | None = None
):
    return TtMoEBlockV2Layer(mesh, ck, cfg, layer, chunk, cache_dir=cache_dir, own_rows=own_rows, shared=shared)
