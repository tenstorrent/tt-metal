# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Weight cache of the qmk decode stack: every per-chip device-layout weight tensor of the 40 layers + the head,
converted once (block-float packing, bank/stream layouts) and stored as ttnn host tensors, loaded back with plain
uploads. doc: see the module-level notes below and tt/mk/MK_DESIGN.md (sharding).

HOW IT STAYS "EXACTLY AS THE STAGES EXPECT": nothing here re-implements a layout. The stages' own setup code runs
(Matvec.setup / Experts.setup / add_gr_read, tt/mk/*) on the real mesh, with ttnn.to_device intercepted: the host
tensor a stage is about to upload is dumped instead (one file per chip). At load time the SAME stage code runs again
on placeholder weights (zero-stride tensors / meta tensors: no memory, no packing), ttnn.from_torch of the weight blob
is stubbed and ttnn.to_device returns the pre-uploaded cached tensor: every other thing the stage derives from its
weights (nc, ranges, tiles_r, table of expert addresses ...) is computed by the stage itself. So a stage that changes
its layout changes the fingerprint of this cache (stale -> StaleCache) instead of silently loading wrong bytes.

    # once (device job, tools/devjob.sh): python -m models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache build [--layers 0-39]
    lw = load_layer(mesh, out_dir, L, batch=B)             # uploads the layer's weights (dict name -> mesh tensor)
    for lw in load_layers(mesh, out_dir, range(40), batch=B):   # same, reading the next layer's files ahead
        ...
    lw.weights.layer_weights()  # tt/mk/layer.py Gdn/QsaLayerWeights with placeholder matrices (hc_norm, GDN constants,
                                # QSA norms are real); or lw.weights.gr("attn"), .moe, .gdn_in ... piecewise
    with lw.inject():                                      # stages pick their weight tensors from lw by stage name
        h = build_gdn_layer(mesh, lw.weights.layer_weights(), B, stream, st)     # unchanged layer.py code
    (the head: lw = load_layer(mesh, out_dir, "head", batch=B): lw["emb"] (the embedding tensor head_stage expects),
     lw.inject() for the "mix" GR read and "lm_head" (weights.gr("mix"), weights.lm_head placeholder))

Stage names (the `name` of the Matvec / Experts as the stages build them): GR "attn" / "mlp" / "mix" ->
"{gr}_down", "{gr}_up"; MoE add_moe(name="moe") -> "moe_router", "moe_xp"; GDN "in_proj", "out_proj"; QSA "qkv_proj",
"out_proj"; PLE "pl_key", "pl_val"; head "lm_head". `lw.inject(rename={"their_name": "cached_name"})` maps other names.
Files: ttnn.dump_tensor insists on the .tensorbin extension: layer_XX/<name>.<chip>.tensorbin (replicated tensors: one
file <name>.rep.tensorbin), layer_XX/small.pt (norm vectors, GDN constants: tiny), layer_XX/manifest.json.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import os
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch

import ttnn

MF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(MF, "..", "..", ".."))
from models.autoports.qwen_qwen4_35b_a3b.reference.common import cache_root as _cache_root  # noqa: E402

DEFAULT_ROOT = _cache_root() or "/home/ubuntu/bringup/cache"
CAPTURE_VERSION = 6  # bump when this file's capture recipe changes
NLAYERS = 40
VARIANTS = (
    1,
    8,
    16,
    32,
)  # batch buckets whose GR layouts are captured: (NG, HV, XL) = (16, 1, 0), (16, 1, 1), (32, 1, 1), (32, 2, 1); XL is
# gr_stage.gr_x_local (QMK_GR_XL, QMK_GR_NOFF): under NOFF bucket 1 keys (16, 1, 1) and loads B 8's ng16x (no new capture)
QSA_LAYERS = tuple(range(3, 40, 4))
PLE_LAYER = 1
PRODUCER = (4, 4)

PRECISIONS = {
    # PRECISION.md v1 decision: dense bf8, experts bf8, GR bf16, router bf16, LM head bf8, PLE bf8
    "v1": dict(dense="bf8", gr="bf16", router="bf16", experts="bf8", lm_head="bf8", ple="bf8"),
    # the most precise config the stages run (bf16 dense / GR / router / head; experts stay bf8: bf16 would not fit)
    "bf16": dict(dense="bf16", gr="bf16", router="bf16", experts="bf8", lm_head="bf16", ple="bf16"),
}


class StaleCache(RuntimeError):
    pass


def default_dir(precision: str = "v1") -> str:
    return os.path.join(DEFAULT_ROOT, f"qwen4_weights_{precision}")


def is_qsa(L: int) -> bool:
    return L in QSA_LAYERS or L == 40  # 40: the MTP drafter's decoder layer (tt/spec_mtp.py MtpCheckpoint)


# ---------------------------------------------------------------------------------------------------------------------
# placeholders (the stage code runs on them at load time)
# ---------------------------------------------------------------------------------------------------------------------
def ph(*shape):
    """a [shape] fp32 tensor that owns no memory (stride 0): enough for the stage's shape logic and the zero-fill it does"""
    return torch.zeros(()).expand(*shape)


def meta(*shape):
    return torch.empty(*shape, device="meta")


# ---------------------------------------------------------------------------------------------------------------------
# fingerprints
# ---------------------------------------------------------------------------------------------------------------------
def _stage_modules():
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import (
        experts,
        gdn_layout,
        gdn_ref,
        gr_stage,
        head_stage,
        matvec,
        moe_stage,
        ple_stage,
        qsa_ref,
        qsa_stage,
    )

    return dict(experts=experts, gdn_layout=gdn_layout, gdn_ref=gdn_ref, gr_stage=gr_stage, head_stage=head_stage,
                matvec=matvec, moe_stage=moe_stage, ple_stage=ple_stage, qsa_ref=qsa_ref, qsa_stage=qsa_stage)  # fmt: skip


RECIPE_KEYS = ("moe.MoeWeights.from_tensors", "moe.MoeWeights.from_checkpoint", "gr.GrWeights",
               "gdn_ref.chip_slice", "layer.GdnLayerWeights.load", "layer.QsaLayerWeights.load", "ple.PleWeights",
               "ple._key_perm", "head.embedding_tensor", "wc.capture_version")  # fmt: skip


def prep_fingerprints() -> dict:
    """sha256 of the SOURCE of every function that decides a cached layout (not of whole files: kernel-side edits in
    the stage .py files do not stale the cache) + the git blob hash of each stage file (informational / strict)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import layer as LY

    m = _stage_modules()
    fns = {
        "matvec.Matvec.setup": m["matvec"].Matvec.setup,
        "matvec.Matvec._split": m["matvec"].Matvec._split,
        "matvec.Matvec._weights": m["matvec"].Matvec._weights,
        "matvec.quantize": m["matvec"].quantize,
        "experts.Experts._bank_layout": m["experts"].Experts._bank_layout,
        "experts.Experts._weights": m["experts"].Experts._weights,
        "moe.MoeWeights.from_tensors": m["moe_stage"].MoeWeights.from_tensors,
        "moe.MoeWeights.from_checkpoint": m["moe_stage"].MoeWeights.from_checkpoint,
        "gr.add_gr_read": m["gr_stage"].add_gr_read,
        "gr._up_perm": m["gr_stage"]._up_perm,
        "gr.Layout": m["gr_stage"].Layout,
        "gr.GrWeights": m["gr_stage"].GrWeights,
        "gdn_ref.chip_slice": m["gdn_ref"].chip_slice,
        "gdn_layout.head_constants": m["gdn_layout"].head_constants,
        "gdn_layout.conv_to_records": m["gdn_layout"].conv_to_records,
        "layer.GdnLayerWeights.load": LY.GdnLayerWeights.load,
        "layer.QsaLayerWeights.load": LY.QsaLayerWeights.load,
        "qsa_ref.Weights": m["qsa_ref"].Weights,
        "qsa_stage.const_tiles": m["qsa_stage"].const_tiles,
        "ple.PleWeights": m["ple_stage"].PleWeights,
        "ple._key_perm": m["ple_stage"]._key_perm,
        "head.embedding_tensor": m["head_stage"].embedding_tensor,
        "wc.capture_version": CAPTURE_VERSION,
    }
    out = {}
    for k, f in fns.items():
        src = f if isinstance(f, int) else inspect.getsource(f)
        out[k] = hashlib.sha256(str(src).encode()).hexdigest()[:16]
    return out


def _blob_hash(host) -> str:
    h = hashlib.sha256()
    for sh in ttnn.get_device_tensors(host):
        t = ttnn.to_torch(sh).float().contiguous()
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()[:16]


def layout_probe(mesh, rpb: int = 3) -> dict:
    """BEHAVIOURAL fingerprint of the stages' weight layouts: the stages' own setup code on small seeded weights (real
    shapes where the layout depends on them), hash of the blobs they would upload. A stage edit that changes a layout
    changes this; one that does not (kernel args, destinations ...) does not."""
    g = torch.Generator().manual_seed(1234)
    r = lambda *sh: torch.randn(*sh, generator=g)  # noqa: E731
    ctx = _Ctx("capture")
    out = {}
    # the fingerprint is of the CODE at the default layout: the GR layout switches (gr_x_local: QMK_GR_NOFF / QMK_GR_XL /
    # QMK_GR_XL_RB) only pick another cached variant (the x_local form is probed at bt 8), so they must not change it
    # (QMK_GR_NOFF=1 made the bt 1 probe x_local: StaleCache 'pg_down.b1' on a fresh cache, hdbatch_1 2026-12-05)
    env_keep = {k: os.environ.pop(k) for k in ("QMK_GR_NOFF", "QMK_GR_XL", "QMK_GR_XL_RB") if k in os.environ}
    try:
        _probe_records(ctx, mesh, rpb, r)
    finally:
        os.environ.update(env_keep)
    for name, rec in sorted(ctx.records.items()):
        out[name] = _blob_hash(rec["host"])
        out[name + ".sig"] = json.dumps(_stage_sig(rec["stage"]), sort_keys=True)
        out[name + ".mc"] = json.dumps(_mc_json(rec["mc"]), sort_keys=True)
    return out


def _probe_records(ctx, mesh, rpb, r):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrWeights

    with _patched(ctx):
        capture_matvec(ctx, mesh, rpb, "p_bf8", [r(2048, 3088) for _ in range(4)], "bf8")
        capture_matvec(ctx, mesh, rpb, "p_bf16", r(2048, 257), "bf16")
        capture_matvec(ctx, mesh, rpb, "p_odd", [r(1024, 2048) for _ in range(4)], "bf8")
        w = GrWeights(r(8192), r(256, 8192), r(8192, 256), r(4, 8192))
        for bt in (1, 8, 16) if rpb < 4 else (1, 8):  # rpb 4: GR NG 32 (batch 16) does not fit (29 free cores)
            capture_gr(ctx, mesh, rpb, "pg", w, "bf16", bt)
            ctx.records[f"pg_up.b{bt}"] = ctx.records.pop("pg_up")
            ctx.records[f"pg_down.b{bt}"] = ctx.records.pop("pg_down")
        for ks in (2, 8):
            capture_experts(ctx, mesh, rpb, f"pe{ks}", [r(3, 2048, 256) for _ in range(4)],
                            [r(3, 128, 2048) for _ in range(4)], "bf8", ks=ks)  # fmt: skip


def stage_file_hashes() -> dict:
    out = {}
    for rel in (
        "tt/mk/matvec.py",
        "tt/mk/experts.py",
        "tt/mk/moe_stage.py",
        "tt/mk/gr_stage.py",
        "tt/mk/gdn_stage.py",
        "tt/mk/gdn_layout.py",
        "tt/mk/qsa_stage.py",
        "tt/mk/qsa_ref.py",
        "tt/mk/head_stage.py",
        "tt/mk/ple_stage.py",
        "tt/mk/builder.py",
    ):
        p = os.path.join(MF, rel)
        out[rel] = subprocess.run(["git", "hash-object", p], capture_output=True, text=True).stdout.strip()
    return out


def checkpoint_id(ck) -> dict:
    idx = os.path.join(ck.path, "model.safetensors.index.json")
    return dict(snapshot=os.path.basename(os.path.normpath(ck.path)),
                index_sha=hashlib.sha256(open(idx, "rb").read()).hexdigest()[:16])  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------------
# capture / inject context: patches the weight upload of the stages
# ---------------------------------------------------------------------------------------------------------------------
BLOCKFLOAT = ("bf8", "bf4")


class _Stub:
    """what ttnn.from_torch returns for a weight blob at load time"""


class _DummyDev:
    """what ttnn.to_device returns at capture time (the experts stage reads buffer_address() right away)"""

    def buffer_address(self):
        return 0


def _mc_json(mc) -> dict:
    s = mc.shard_spec
    rs = s.grid.ranges()
    return dict(layout=str(mc.memory_layout).split(".")[-1], buffer=str(mc.buffer_type).split(".")[-1],
                shape=list(s.shape), grid=[[r.start.x, r.start.y, r.end.x, r.end.y] for r in rs],
                orient=str(s.orientation).split(".")[-1])  # fmt: skip


def _mc_from_json(j) -> "ttnn.MemoryConfig":
    if j is None:
        return ttnn.DRAM_MEMORY_CONFIG
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(a, b), ttnn.CoreCoord(c, d)) for a, b, c, d in j["grid"]])
    spec = ttnn.ShardSpec(grid, list(j["shape"]), getattr(ttnn.ShardOrientation, j["orient"]))
    return ttnn.MemoryConfig(getattr(ttnn.TensorMemoryLayout, j["layout"]), getattr(ttnn.BufferType, j["buffer"]), spec)


class _Ctx:
    def __init__(self, mode: str, items: dict | None = None, rename: dict | None = None, batch: int | None = None):
        self.mode, self.cur, self.stage = mode, None, None
        self.records: dict = {}  # capture: stage name -> dict(host=, mc=, stage=)
        self.items = items or {}  # inject: stage name -> (device tensor, item meta)
        self.rename = rename or {}
        self.batch = batch
        self.used: set = set()


# stages whose "weights" are constants built in code (placement matrices), not checkpoint data: never cached, uploaded
# as usual inside inject()
CONST_STAGES = ("pl_gather", "hd_xchg")


@contextlib.contextmanager
def _patched(ctx: _Ctx):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import experts, matvec

    o_to_device, o_from_torch = ttnn.to_device, ttnn.from_torch
    o_mv_setup, o_xp_setup = matvec.Matvec.setup, experts.Experts.setup
    o_q_mv, o_q_xp = matvec.quantize, experts.quantize

    def ident(w, dtype):  # the reference copy of the quantized weights: not needed (and slow) here
        return w.float()

    def key(stage):
        return ctx.rename.get(stage.name, stage.name)

    def wrap(orig):
        def setup(self, b):
            ctx.cur, ctx.stage = key(self), self
            ctx.b = b
            try:
                return orig(self, b)
            finally:
                ctx.cur = ctx.stage = None

        return setup

    def from_torch(t, *a, **kw):
        if ctx.mode == "inject" and ctx.cur is not None and ctx.cur not in CONST_STAGES and isinstance(t, torch.Tensor):
            dt, lay = kw.get("dtype"), kw.get("layout")
            if (
                kw.get("device") is None
                and kw.get("mesh_mapper") is not None
                and (t.is_meta or (lay == ttnn.TILE_LAYOUT and dt in (ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.bfloat16)))
            ):
                return _Stub()  # fmt: skip
        return o_from_torch(t, *a, **kw)

    def to_device(host, mesh, *a, **kw):
        if ctx.cur is None or ctx.cur in CONST_STAGES:
            return o_to_device(host, mesh, *a, **kw)
        mc = kw.get("memory_config")
        if ctx.mode == "capture":
            ctx.records[ctx.cur] = dict(host=host, mc=mc, stage=ctx.stage)
            return _DummyDev()
        if ctx.cur not in ctx.items:
            raise KeyError(f"stage '{ctx.cur}' uploads weights but the cache has no item of that name "
                           f"(have: {sorted(ctx.items)}); use inject(rename={{...}})")  # fmt: skip
        dev, it = ctx.items[ctx.cur]
        _check_item(ctx, ctx.stage, it, mc)
        ctx.used.add(ctx.cur)
        return dev

    ttnn.to_device, ttnn.from_torch = to_device, from_torch
    matvec.Matvec.setup, experts.Experts.setup = wrap(o_mv_setup), wrap(o_xp_setup)
    matvec.quantize, experts.quantize = ident, ident
    try:
        yield ctx
    finally:
        ttnn.to_device, ttnn.from_torch = o_to_device, o_from_torch
        matvec.Matvec.setup, experts.Experts.setup = o_mv_setup, o_xp_setup
        matvec.quantize, experts.quantize = o_q_mv, o_q_xp


def _stage_sig(stage) -> dict:
    """the parameters of a stage that decide its weight layout"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts

    if isinstance(stage, Experts):
        return dict(kind="experts", E=int(stage.E), wdtype=stage.wdtype, ks=int(stage.ks))
    return dict(kind="matvec", K=int(stage.K), N=int(stage.N), wdtype=stage.wdtype, nc=int(stage.nc),
                layout=stage.layout)  # fmt: skip


def _check_item(ctx, stage, it, mc):
    """a cached blob is valid for this stage instance only if every layout parameter agrees"""
    sig = _stage_sig(stage)
    for k, v in sig.items():
        if it["sig"].get(k) != v:
            raise StaleCache(f"stage '{stage.name}': {k} = {v} but the cache was built with {it['sig'].get(k)} "
                             f"(precision / stage parameters differ from the cache)")  # fmt: skip
    if it.get("ng") is not None and ctx.batch is not None:
        key = _layout_key(ctx.b.batch)
        if key != _item_key(it):
            raise StaleCache(f"stage '{stage.name}': cached for (NG, HV, XL) = {_item_key(it)} (batch "
                             f"{ctx.batch}), the builder has batch {ctx.b.batch} {key}")  # fmt: skip
    if mc is not None and it.get("mc") is not None and _mc_json(mc) != it["mc"]:
        raise StaleCache(f"stage '{stage.name}': memory config {_mc_json(mc)} != cached {it['mc']}")


# ---------------------------------------------------------------------------------------------------------------------
# capture harness (real stage setup on the real mesh)
# ---------------------------------------------------------------------------------------------------------------------
def _builder(mesh, rpb, batch=1, chunk_bytes=16384, tiny=False):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import XFeed

    b = MkBuilder(mesh, batch=batch, rpb=rpb, chunk_bytes=chunk_bytes, tiny=tiny)
    return b, XFeed


def capture_matvec(ctx, mesh, rpb, name, w, wdtype, *, nc=None, layout="contig"):
    """the weights of ONE Matvec: the stage's own setup, on a builder with the same reader placement"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import Matvec, OutL1

    b, XFeed = _builder(mesh, rpb)
    k = int((w[0] if isinstance(w, (list, tuple)) else w).shape[0])
    xf = b.add(XFeed("x", PRODUCER, k))
    b.add(Matvec(name, w, xf, wdtype=wdtype, out=OutL1([PRODUCER], 0, "cap"), nc=nc, layout=layout))


def capture_experts(ctx, mesh, rpb, name, gu, dn, wdtype, ks=2):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.matvec import OutL1
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import MoeTopkFeed

    b, XFeed = _builder(mesh, rpb)
    xf = b.add(XFeed("x", PRODUCER, 2048))
    tkc = (3, 0) if (3, 0) not in set(b.rect_cores) else _free_cores(b, 1)[0]  # rpb 4: (3, 0) is a reader-rect core
    tk = b.add(MoeTopkFeed("tk", tkc))
    b.add(Experts(name, gu, dn, xf, tk, wdtype=wdtype, out=OutL1([PRODUCER], 0, "cap"), ks=ks))


def _free_l1(b, *more):
    """deallocates the device tensors a capture builder made (GR landing buffers, a GR stream's r / mask, stage
    scratch): the captured weights are host copies in ctx.records, but the records keep the stage, hence these
    tensors, alive until the layer is done. Without this, layer 40's GR captures held up to 1.1 MB of the 1.24 MB L1
    bank (more with fewer GC passes), and an in-server MTP cache build (spec_mtp.ensure_caches) could hit L1 OOM."""
    ts = list(b.extra_tensors) + [t for s in b.stages for t in s.tensors()] + list(more)
    b.extra_tensors.clear()
    for t in ts:
        if isinstance(t, ttnn.Tensor) and t.storage_type() == ttnn.StorageType.DEVICE and t.is_allocated():
            ttnn.deallocate(t)


def _free_cores(b, n):
    used = set(b.rect_cores) | {c for cs in b.roles.values() for c in cs} | {PRODUCER}
    gx, gy = b.grid
    cores = [(x, y) for x in range(gx) for y in range(gy) if (x, y) not in used][:n]
    if len(cores) != n:
        raise ValueError(f"{len(cores)} free cores, needs {n}")
    return cores


def capture_gr(ctx, mesh, rpb, name, w, wdtype, batch):
    """GR read of `name` at a batch (NG = 16 for batch <= 8, 32 for <= 16): the real add_gr_read"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout, add_gr_read, gr_x_local

    lay = Layout(batch)
    # x_local at RB 1 (QMK_GR_NOFF / QMK_GR_XL at B 1..4) builds only with tiny tiles, as the decode stack runs it; the
    # captured weights do not depend on the tile rows (tests/check_gr_xl_cache.py: bitwise equal to the ng16x variant)
    b, _ = _builder(mesh, rpb, batch=batch, tiny=bool(gr_x_local(lay) and lay.RB == 1))
    ng = lay.NG
    stream = GrStream(mesh, batch, _free_cores(b, ng))
    add_gr_read(b, name, stream, w, wdtype=wdtype)
    _free_l1(b, stream.r, stream.mm)
    del stream, b
    return ng


def _layout_key(batch: int) -> tuple:
    """(NG, HV, XL) of the GR layout at a batch: the variants of the GR weights (XL: x_local W_down, gr_x_local)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import Layout, gr_x_local

    lay = Layout(batch)
    return lay.NG, lay.HV, int(gr_x_local(lay))


def _item_key(it) -> tuple:
    hv = it.get("hv") or 1
    return it["ng"], hv, it.get("xl", int(hv != 1))


def _vsuffix(batch: int) -> str:
    ng, hv, xl = _layout_key(batch)
    return f"ng{ng}" + (f"h{hv}" if hv != 1 else "") + ("x" if xl and hv == 1 else "")


def _parse_var(var: str):
    """ "ng16" -> (16, 1), "ng32h2" -> (32, 2), other -> (None, None)"""
    m = re.fullmatch(r"ng(\d+)(?:h(\d+))?(x)?", var)
    if not m:
        return None, None, None
    hv = int(m.group(2) or 1)
    return int(m.group(1)), hv, int(hv != 1 or bool(m.group(3)))


def _gr_order(variants):
    """two-halves (HV 2) layouts first: their W_down variant is renamed away before the HV 1 W_down (shared by the HV 1
    layouts) is captured"""
    return sorted(variants, key=lambda bt: -int(_layout_key(bt)[1] != 1 or _layout_key(bt)[2]))


def _gr_rename(ctx, nm: str, bt: int):
    """W_up per (NG, HV); W_down (| W_inj) is shared by the HV 1 layouts (identical blobs), its own variant at HV 2"""
    v = _vsuffix(bt)
    ctx.records[f"{nm}_up.{v}"] = ctx.records.pop(f"{nm}_up")
    if _layout_key(bt)[1] != 1 or _layout_key(bt)[2]:
        ctx.records[f"{nm}_down.{v}"] = ctx.records.pop(f"{nm}_down")


# ---------------------------------------------------------------------------------------------------------------------
# what a layer contains
# ---------------------------------------------------------------------------------------------------------------------
def _gr_prefix(L, which):
    return f"layers.{L}.{which}_hyper_connection."


@dataclass
class Item:
    name: str
    fn: object  # callable(ctx) running the capture harness
    ng: int | None = None
    pre: str = ""  # variant suffix of the file name


def _precision(precision):
    return dict(PRECISIONS[precision]) if isinstance(precision, str) else dict(precision)


def capture_layer(ctx, mesh, ck, L, prec, rpb, variants=VARIANTS):
    """runs every weight-bearing stage setup of layer L under ctx (capture mode); returns the small tensors. The
    per-chip slicing of the projections is tt/mk/layer.py's (Gdn/QsaLayerWeights.load): the weights of the layer
    programs the integration builds"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import GdnLayerWeights, QsaLayerWeights

    small = {}
    lw = (QsaLayerWeights if is_qsa(L) else GdnLayerWeights).load(ck, L)
    for nm, w in (("attn", lw.gr_attn), ("mlp", lw.gr_mlp)):
        small[f"hc_{nm}"] = w.hc_norm.clone()
        for bt in _gr_order(variants):
            capture_gr(ctx, mesh, rpb, nm, w, prec["gr"], bt)
            _gr_rename(ctx, nm, bt)
    if is_qsa(L):
        capture_matvec(ctx, mesh, rpb, "qkv_proj", lw.w_in, prec["dense"])
        n = lw.norms
        small["qsa"] = dict(q_norm=n.q_norm, k_norm=n.k_norm, iq_norm=n.iq_norm, ik_norm=n.ik_norm)
    else:
        capture_matvec(ctx, mesh, rpb, "in_proj", lw.w_in, prec["dense"])
        small["gdn_params"] = lw.params
    capture_matvec(ctx, mesh, rpb, "out_proj", lw.w_out, prec["dense"])
    mw = lw.moe
    capture_matvec(ctx, mesh, rpb, "moe_router", mw.wr, prec["router"])
    capture_experts(ctx, mesh, rpb, "moe_xp", mw.gu, mw.dn, prec["experts"])
    del mw, lw
    if L == PLE_LAYER:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import Layout
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ple_stage import PleWeights, _key_perm

        pw = PleWeights(ck)
        # the sfpu glue (add_ple default) permutes the key projection's columns per NG (its _add_glue_sfpu)
        for bt in variants:
            lay = Layout(bt)
            wk = pw.key_proj.float().T[:, _key_perm(lay.NG, lay.T)].contiguous()
            capture_matvec(ctx, mesh, rpb, "pl_key", wk, prec["ple"])
            ctx.records[f"pl_key.{_vsuffix(bt)}"] = ctx.records.pop("pl_key")
        capture_matvec(ctx, mesh, rpb, "pl_val", pw.value_proj.float().T.contiguous(), prec["ple"])
        small["ple"] = dict(norm_key=pw.norm_key, norm_query=pw.norm_query, norm_conv=pw.norm_conv, conv=pw.conv)
    return small


def capture_head(ctx, mesh, ck, prec, rpb, variants=VARIANTS):
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrWeights
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.head_stage import NCHIP, VCHIP

    small = {}
    mixer = GrWeights.from_checkpoint(ck, "hyper_connection_mixer.", inject=False)
    small["hc_mix"] = mixer.hc_norm.clone()
    for bt in _gr_order(variants):
        capture_gr(ctx, mesh, rpb, "mix", mixer, prec["gr"], bt)
        _gr_rename(ctx, "mix", bt)
    lm = ck.get("lm_head.weight", dtype=None)
    ws = [lm[c * VCHIP : (c + 1) * VCHIP].float().T.contiguous() for c in range(NCHIP)]
    capture_matvec(ctx, mesh, rpb, "lm_head", ws, prec["lm_head"])
    del ws, lm
    # embedding (replicated bf16 row-major; head_stage.embedding_tensor uploads it directly: same recipe, host only)
    emb = ck.text("embed_tokens.weight", dtype=torch.bfloat16)
    host = ttnn.from_torch(emb, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
    ctx.records["emb"] = dict(host=host, mc=ttnn.DRAM_MEMORY_CONFIG, stage=None, rep=True)
    return small


# ---------------------------------------------------------------------------------------------------------------------
# dump
# ---------------------------------------------------------------------------------------------------------------------
def _dump_records(ctx, mesh, ldir, only_after=None) -> dict:
    items = {}
    for name, r in ctx.records.items():
        stage = r["stage"]
        shards = ttnn.get_device_tensors(r["host"])
        rep = r.get("rep") or (stage is not None and _is_replicated(stage))
        base, _, var = name.partition(".")
        sig = _stage_sig(stage) if stage is not None else dict(kind="raw")
        files = []
        for c, s in enumerate(shards[:1] if rep else shards):
            fn = f"{name}.{'rep' if rep else c}.tensorbin"
            ttnn.dump_tensor(os.path.join(ldir, fn), s)
            files.append(fn)
        it = dict(files=files, rep=bool(rep), dtype=str(shards[0].dtype).split(".")[-1],
                  shape=list(shards[0].shape), layout=str(shards[0].layout).split(".")[-1], sig=sig,
                  mc=_mc_json(r["mc"]) if r["mc"] is not None and r["mc"].shard_spec is not None else None,
                  ng=_parse_var(var)[0], hv=_parse_var(var)[1], xl=_parse_var(var)[2],
                  bytes=sum(os.path.getsize(os.path.join(ldir, f)) for f in files))  # fmt: skip
        items[name] = it
    return items


def _is_replicated(stage) -> bool:
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.experts import Experts

    if isinstance(stage, Experts):
        return not isinstance(stage.gu, (list, tuple))
    return stage.w1 is not None  # one weight tensor for every chip


def build_cache(out_dir=None, layers=range(NLAYERS), precision="v1", head=True, rpb=3, mesh=None, variants=VARIANTS,
                chunk_bytes=16384, ck=None, log=print):  # fmt: skip
    """Converts and stores the weights. Needs the device queue (importing ttnn opens the boards): run it through
    tools/devjob.sh. layers: iterable of layer ids; head: also the final mixer / lm_head / embedding. Resumable:
    a layer whose manifest is present and fresh is skipped. Returns the global manifest dict."""
    from models.autoports.qwen_qwen4_35b_a3b.reference.weights import Checkpoint
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

    prec = _precision(precision)
    pname = precision if isinstance(precision, str) else "custom"
    out_dir = out_dir or default_dir(pname)
    os.makedirs(out_dir, exist_ok=True)
    ck = ck or Checkpoint()
    fp, cid = prep_fingerprints(), checkpoint_id(ck)
    head_info = dict(precision=prec, rpb=rpb, chunk_bytes=chunk_bytes, variants=list(variants), fingerprints=fp,
                     files=stage_file_hashes(), checkpoint=cid, ttnn_dump_ext=".tensorbin")  # fmt: skip
    own = mesh is None
    mesh = mesh or open_mesh()
    t_all = time.time()
    try:
        head_info["readers"] = _reader_sig(mesh, rpb)
        t_p = time.time()
        head_info["layout_probe"] = layout_probe(mesh, rpb)
        log(f"layout probe {time.time() - t_p:.1f}s")
        gm = _read_global(out_dir)
        gm.update(head_info)
        gm.setdefault("layers", {})
        todo = [(f"layer_{L:02d}", L) for L in layers] + ([("head", None)] if head else [])
        for lname, L in todo:
            ldir = os.path.join(out_dir, lname)
            mpath = os.path.join(ldir, "manifest.json")
            if os.path.exists(mpath):
                old = json.load(open(mpath))
                if _same_inputs(old, head_info):
                    log(f"{lname}: fresh, skipped")
                    continue
            os.makedirs(ldir, exist_ok=True)
            for f in os.listdir(ldir):
                os.remove(os.path.join(ldir, f))
            t0 = time.time()
            ctx = _Ctx("capture")
            with _patched(ctx):
                small = capture_head(ctx, mesh, ck, prec, rpb, variants) if L is None else \
                    capture_layer(ctx, mesh, ck, L, prec, rpb, variants)  # fmt: skip
                t_conv = time.time() - t0
            t1 = time.time()
            items = _dump_records(ctx, mesh, ldir)
            torch.save(small, os.path.join(ldir, "small.pt"))
            man = dict(layer=L, items=items, bytes=sum(i["bytes"] for i in items.values()),
                       prep_s=round(t_conv, 2), dump_s=round(time.time() - t1, 2), **{k: head_info[k] for k in (
                           "precision", "rpb", "chunk_bytes", "variants", "fingerprints", "checkpoint", "readers", "layout_probe")})  # fmt: skip
            json.dump(man, open(mpath, "w"), indent=1)
            gm["layers"][lname] = dict(bytes=man["bytes"], prep_s=man["prep_s"], dump_s=man["dump_s"])
            log(f"{lname}: {man['bytes'] / 1e6:.0f} MB, prep {t_conv:.1f}s dump {man['dump_s']:.1f}s "
                f"(total {time.time() - t_all:.0f}s)")  # fmt: skip
            del ctx, small, items
            gc.collect()
        json.dump(gm, open(os.path.join(out_dir, "manifest.json"), "w"), indent=1)
        return gm
    finally:
        if own:
            close_mesh(mesh)


def _read_global(out_dir):
    p = os.path.join(out_dir, "manifest.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _same_inputs(man, info) -> bool:
    rec = lambda d: {k: v for k, v in d.get("fingerprints", {}).items() if k in RECIPE_KEYS}  # noqa: E731
    return rec(man) == rec(info) and all(man.get(k) == info[k] for k in (
        "precision", "rpb", "chunk_bytes", "variants", "checkpoint", "readers", "layout_probe"))  # fmt: skip


def _reader_sig(mesh, rpb):
    """the reader placement facts that decide weight layouts: banks / index per rank (rank = bank * rpb + j)"""
    from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder

    b = MkBuilder(mesh, batch=1, rpb=rpb)
    return dict(banks=list(b.readers.banks), idx=list(b.readers.idx), rpb=b.readers.rpb)


# ---------------------------------------------------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------------------------------------------------
_FRESH: dict = {}


def check_fresh(out_dir, mesh=None, strict=False) -> dict:
    """raises StaleCache when the data recipe (per-chip slicing code), the checkpoint, the reader placement or the
    stages' weight LAYOUTS (behavioural probe, needs mesh) differ from what built the cache. strict: also any source
    change of the layout functions / stage files"""
    gm = _read_global(out_dir)
    if not gm:
        raise StaleCache(f"{out_dir}: no manifest.json (build the cache first)")
    fp = prep_fingerprints()
    bad = [k for k in RECIPE_KEYS if fp[k] != gm["fingerprints"].get(k)]
    if bad:
        raise StaleCache(f"{out_dir}: weight recipe changed since the cache was built: {bad}")
    if strict:
        bad = [k for k in fp if fp[k] != gm["fingerprints"].get(k)]
        fh = stage_file_hashes()
        bad += [k for k in fh if fh[k] != gm["files"].get(k)]
        if bad:
            raise StaleCache(f"{out_dir}: stage sources changed (strict): {bad}")
    if mesh is not None:
        lp = layout_probe(mesh, gm["rpb"])
        bad = sorted(
            k for k in set(lp) | set(gm.get("layout_probe", {})) if lp.get(k) != gm.get("layout_probe", {}).get(k)
        )
        if bad:
            raise StaleCache(f"{out_dir}: a stage's weight layout changed since the cache was built: {bad}")
    from models.autoports.qwen_qwen4_35b_a3b.reference.common import CKPT

    cid = dict(snapshot=os.path.basename(os.path.normpath(CKPT)),
               index_sha=hashlib.sha256(open(os.path.join(CKPT, "model.safetensors.index.json"), "rb").read())
               .hexdigest()[:16])  # fmt: skip
    if cid != gm["checkpoint"]:
        raise StaleCache(f"{out_dir}: checkpoint {gm['checkpoint']} != {cid}")
    if mesh is not None and _reader_sig(mesh, gm["rpb"]) != gm["readers"]:
        raise StaleCache(f"{out_dir}: reader placement differs")
    return gm


class LayerWeights:
    """a loaded layer / head: .tensors {stage name: mesh tensor}, .items (manifest entries), .small (torch)"""

    def __init__(self, mesh, ldir, man, tensors, small, batch, load_s):
        self.mesh, self.dir, self.man, self.tensors, self.small = mesh, ldir, man, tensors, small
        self.batch, self.load_s = batch, load_s
        self.layer = man["layer"]
        self.weights = Placeholders(self)

    @contextlib.contextmanager
    def inject(self, rename: dict | None = None):
        """within the block the stages' weight uploads return the cached tensors (matched by stage name)"""
        items = {n: (t, self.man["items"][n]) for n, t in self.tensors.items()}
        ctx = _Ctx("inject", items=items, rename=rename, batch=self.batch)
        with _patched(ctx):
            yield ctx
        unused = set(items) - ctx.used
        if unused:
            print(f"[weight_cache] layer {self.layer}: cached tensors not consumed by a stage: {sorted(unused)}")

    def __getitem__(self, name):
        return self.tensors[name]


def _load_host(ldir, it, pool=None):
    hs = [ttnn.load_tensor(os.path.join(ldir, f)) for f in it["files"]]
    return hs


def _plan(out_dir, L, batch):
    pass

    lname = L if isinstance(L, str) else f"layer_{L:02d}"
    ldir = os.path.join(out_dir, lname)
    man = json.load(open(os.path.join(ldir, "manifest.json")))
    key = _layout_key(batch)
    want = {}
    # shared items first, then this layout's variants (an HV 2 W_down variant replaces the shared W_down)
    for name, it in sorted(man["items"].items(), key=lambda kv: kv[1]["ng"] is not None):
        if it["ng"] is not None and _item_key(it) != key:
            continue
        want[name.split(".ng")[0]] = (name, it)
    return ldir, man, want


# shared uploads (served: decode stacks of several batch buckets over ONE copy of the weights). None = off: every
# load_layer uploads its own tensors (tests); share_uploads() turns it on for the process: a tensor is keyed by
# (cache dir, layer dir, manifest item name incl. its ".ng" variant), uploaded once and kept alive by this dict.
_SHARED: dict | None = None


def share_uploads(on: bool = True):
    global _SHARED
    _SHARED = {} if on else None


def shared_bytes() -> dict:
    """{item name: per-chip bytes} of the shared uploads (DRAM accounting)"""
    out = {}
    for (_, ldir, name), t in (_SHARED or {}).items():
        out[f"{os.path.basename(ldir)}/{name}"] = int(t.buffer().size()) if hasattr(t, "buffer") else 0
    return out


def read_host(out_dir, L, batch: int = 1, names=None, pool=None):
    """disk -> host tensors of layer L (no device work: can run ahead on a thread): a handle for load_layer(host=)"""
    ldir, man, want = _plan(out_dir, L, batch)
    pool = pool or ThreadPoolExecutor(8)
    futs = {k: pool.submit(_load_host, ldir, it) for k, (n, it) in want.items()
            if (names is None or k in names) and not (_SHARED is not None and (out_dir, ldir, n) in _SHARED)}  # fmt: skip
    return dict(ldir=ldir, man=man, want=want, futs=futs, small=pool.submit(torch.load, os.path.join(ldir, "small.pt")))


def load_layer(mesh, out_dir, L, batch: int = 1, check: bool = True, sync: bool = True, names=None, host=None):
    """Uploads layer L (L = "head": mixer, lm_head, embedding) -> LayerWeights. batch decides which W_up variant
    (NG 16 for batch <= 8, 32 for <= 16) of the GR reads is loaded. host: a read_host() handle (prefetched)."""
    if check and out_dir not in _FRESH:
        _FRESH[out_dir] = check_fresh(out_dir, mesh)
    t0 = time.time()
    h = host or read_host(out_dir, L, batch, names)
    tensors, items = {}, {}
    ncores = mesh.shape[0] * mesh.shape[1]
    if _SHARED is not None:
        for k, (n, it) in h["want"].items():
            if (names is None or k in names) and (out_dir, h["ldir"], n) in _SHARED:
                tensors[k], items[k] = _SHARED[(out_dir, h["ldir"], n)], it
    for k, fut in h["futs"].items():
        n, it = h["want"][k]
        hs = fut.result()
        if it["rep"]:
            hs = hs * ncores
        tensors[k] = ttnn.to_device(ttnn.from_host_shards(hs, mesh.shape), mesh, memory_config=_mc_from_json(it["mc"]))
        items[k] = it
        if _SHARED is not None:
            _SHARED[(out_dir, h["ldir"], n)] = tensors[k]
    if sync:
        ttnn.synchronize_device(mesh)
    return LayerWeights(mesh, h["ldir"], dict(h["man"], items=items), tensors, h["small"].result(), batch,
                        time.time() - t0)  # fmt: skip


def load_layers(mesh, out_dir, layers, batch: int = 1, ahead: int = 1):
    """generator over LayerWeights with the NEXT `ahead` layers' files read while the current one uploads"""
    layers = list(layers)
    pool = ThreadPoolExecutor(8)
    pend = {}
    for i, L in enumerate(layers):
        for j in range(i, min(len(layers), i + 1 + ahead)):
            if j not in pend:
                pend[j] = read_host(out_dir, layers[j], batch, pool=pool)
        yield load_layer(mesh, out_dir, L, batch, host=pend.pop(i))


class Placeholders:
    """stage-ready weight objects whose big tensors are placeholders (the cached device tensors replace them)"""

    def __init__(self, lw: LayerWeights):
        self.lw = lw
        self.small = lw.small

    def gr(self, name: str, inject: bool = True):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrWeights

        hc = self.small[{"attn": "hc_attn", "mlp": "hc_mlp", "mix": "hc_mix"}[name]]
        return GrWeights(hc, ph(256, 8192), ph(8192, 256), ph(4, 8192) if inject and name != "mix" else None)

    @property
    def moe(self):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.moe_stage import MoeWeights

        return MoeWeights([meta(257, 2048, 256) for _ in range(4)], [meta(257, 128, 2048) for _ in range(4)],
                          ph(2048, 257))  # fmt: skip

    @property
    def gdn_in(self):
        return [ph(2048, 3088) for _ in range(4)]

    @property
    def gdn_out(self):
        return [ph(1024, 2048) for _ in range(4)]

    @property
    def gdn_params(self):
        return self.small["gdn_params"]

    @property
    def qsa_proj(self):
        return [ph(2048, 3200) for _ in range(4)]

    @property
    def qsa_o(self):
        return [ph(1024, 2048) for _ in range(4)]

    @property
    def qsa_weights(self):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import qsa_ref as R

        n = self.small["qsa"]
        return R.Weights(n["q_norm"], n["k_norm"], n["iq_norm"], n["ik_norm"])

    @property
    def ple(self):
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ple_stage import PleWeights

        w = PleWeights.__new__(PleWeights)
        s = self.small["ple"]
        w.key_proj, w.value_proj = ph(8192, 2048), ph(2048, 2048)
        w.norm_key, w.norm_query, w.norm_conv, w.conv = s["norm_key"], s["norm_query"], s["norm_conv"], s["conv"]
        return w

    def layer_weights(self):
        """tt/mk/layer.py GdnLayerWeights / QsaLayerWeights (placeholders for the big matrices; the real tensors come
        from inject())"""
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import GdnLayerWeights, QsaLayerWeights

        L = self.lw.layer
        common = dict(L=L, gr_attn=self.gr("attn"), gr_mlp=self.gr("mlp"), moe=self.moe)
        if is_qsa(L):
            return QsaLayerWeights(w_in=self.qsa_proj, w_out=self.qsa_o, norms=self.qsa_weights, **common)
        return GdnLayerWeights(w_in=self.gdn_in, w_out=self.gdn_out, params=self.gdn_params, **common)

    @property
    def lm_head(self):
        return ph(248320, 2048)


# ---------------------------------------------------------------------------------------------------------------------
def _parse_layers(s):
    out = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "check"])
    p.add_argument("--layers", default="0-39")
    p.add_argument("--precision", default="v1")
    p.add_argument("--out", default=None)
    p.add_argument("--no-head", action="store_true")
    p.add_argument("--head-only", action="store_true")
    p.add_argument("--rpb", type=int, default=3)
    p.add_argument("--variants", default=None, help="batch variants, e.g. 1,8 (default: all; rpb 4: 1,8)")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    out = a.out or default_dir(a.precision)
    if a.cmd == "build":
        layers = [] if a.head_only else _parse_layers(a.layers)
        var = tuple(int(v) for v in a.variants.split(",")) if a.variants else (VARIANTS if a.rpb < 4 else (1, 8))
        gm = build_cache(out, layers, a.precision, head=not a.no_head, rpb=a.rpb, variants=var)
        print("built", out, {k: v for k, v in gm.get("layers", {}).items()})
    else:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.mesh import close_mesh, open_mesh

        mesh = open_mesh()
        try:
            print(check_fresh(out, mesh, strict=a.strict).get("checkpoint"), "fresh")
        finally:
            close_mesh(mesh)


if __name__ == "__main__":
    main()
