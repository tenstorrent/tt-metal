# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The qmk decode stack: one fused program per layer (tt/mk/layer.py), run back to back over the persistent residual
stream (GrStream, L1 of the glue cores), weights from the on-disk weight cache (tt/weight_cache.py), state on device
(tt/device_state.py). Traced: the 40 programs are captured once and replayed per step.

    st = DeviceState(mesh, B=B, max_ctx=4096, layers=layers, cache_dir=cache_dir)
    st.load_prefilled(golden_dir, range(B))
    ds = DecodeStack(mesh, B, st, cache_dir=cache_dir, layers=layers)
    ds.stream.set(x)            # [B, 8192] fp32 x 4 branches (the embedding / previous step's stream)
    ds.run()                    # every layer program once (host dispatch)
    ds.capture(); ds.replay()   # the same as one trace

Layer programs share their L1 scratch tensors (layer.use_l1_pool, one pool per layer kind: they never run at the same
time); the stream and the device state are the only data carried between programs. Programs are built in two passes
(layer.build_programs: weights are loaded twice; load_s / build_s count both).
"""

from __future__ import annotations

import math
import os
import time

import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt.device_state import ATTN_LAYERS
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.builder import MkBuilder
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.far_stage import DEFAULT_LANES
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gdn_stage import GdnStage
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.gr_stage import GrStream, Layout
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.layer import (
    PRODUCER,
    GdnLayerState,
    L1Arena,
    build_gdn_layer,
    build_head_program,
    build_ple_program,
    build_pos_program,
    build_programs,
    build_qsa_layer,
    free_cores,
)
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ple_stage import PleTable, set_ring
from models.autoports.qwen_qwen4_35b_a3b.tt.weight_cache import PLE_LAYER, load_layer


def glue_cores(mesh, B: int, tiny: bool = False):
    """the GR glue cores every layer program uses (the first free cores outside the producer and the AR lanes)"""
    probe = MkBuilder(mesh, batch=B, tiny=tiny)
    cores = free_cores(probe, [PRODUCER] + [tuple(c) for c in DEFAULT_LANES])[: Layout(B).NG]
    if len(cores) != Layout(B).NG:
        raise ValueError(f"B={B}: {len(cores)} free cores for {Layout(B).NG} GR glue cores")
    return cores


def _check_rpb(cache_dir, B):
    """the stack's builders place readers at builder.DEFAULT_RPB (QMK_RPB): the weight cache must be built at that rpb"""
    import json

    from models.autoports.qwen_qwen4_35b_a3b.tt.mk import builder, matvec

    p = os.path.join(cache_dir, "manifest.json")
    crpb = json.load(open(p)).get("rpb") if os.path.exists(p) else None
    if crpb is not None and crpb != builder.DEFAULT_RPB:
        raise ValueError(f"QMK_RPB={builder.DEFAULT_RPB} but the weight cache {cache_dir} was built at rpb {crpb}")
    if builder.DEFAULT_RPB >= 4 and (B > 8 or not matvec.OUT_ALIGN):
        raise ValueError(f"rpb {builder.DEFAULT_RPB} needs B <= 8 (got {B}) and QMK_MV_OUT_ALIGN=1")


class _NoPool(dict):
    """pools stand-in: every lookup / assignment is None (use_l1_pool(None): no sharing)"""

    def __getitem__(self, k):
        return None

    def __setitem__(self, k, v):
        pass


def _l1_diag(r, ds):
    """restore_l1 failure: the live L1 tensors (gc scan) around the address that could not be placed"""
    import gc

    try:
        mc = r["spec"][3]
        sh = mc.shard_spec.shape if mc.shard_spec is not None else None
        print(f"[l1_diag] want {r['addr']:#x} shape {list(r['spec'][0])} shard {list(sh) if sh else None} "
              f"{r['spec'][1]}", flush=True)  # fmt: skip
        try:
            print(f"[l1_diag] old allocated {r['old'].is_allocated()}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print("[l1_diag] old is_allocated failed:", ex, flush=True)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage

        for k, t in far_stage._SYNC.items():
            try:
                al = t.is_allocated()
                print(f"[l1_diag]   sync {k[1][:3]}.. {t.buffer_address() if al else -1:#x} alloc {al}", flush=True)
            except Exception as ex:  # noqa: BLE001
                print("[l1_diag]   sync ?", ex, flush=True)
        if getattr(ds, "arena", None) is not None:
            print(f"[l1_diag]   arena {ds.arena.address():#x} size {ds.arena.size}", flush=True)
        for q in ds._parked or []:
            if abs(q["addr"] - r["addr"]) < 0x8000:
                try:
                    alloc = q["old"].is_allocated()
                except Exception:  # noqa: BLE001
                    alloc = "?"
                print(f"[l1_diag]   parked rec {q['addr']:#x} {list(q['spec'][0])} {q['spec'][1]} placed "
                      f"{id(q['old']) in getattr(ds, '_diag_new', {})} "
                      f"shard {list(q['spec'][3].shard_spec.shape) if q['spec'][3].shard_spec else None} "
                      f"cores {q['spec'][3].shard_spec.grid.num_cores() if q['spec'][3].shard_spec else None} "
                      f"allocated {alloc} saved {q['host'] is not None}", flush=True)  # fmt: skip
        mine = {id(x) for x in ds.l1_tensors()}
        rows = []
        for o in gc.get_objects():
            if isinstance(o, ttnn.Tensor):
                try:
                    if o.storage_type() != ttnn.StorageType.DEVICE or not o.is_allocated():
                        continue
                    m = o.memory_config()
                    if m.buffer_type != ttnn.BufferType.L1:
                        continue
                    s2 = m.shard_spec.shape if m.shard_spec is not None else None
                    rows.append((int(o.buffer_address()), list(o.shape), list(s2) if s2 else None, str(o.dtype),
                                 id(o) in mine))  # fmt: skip
                except Exception:  # noqa: BLE001
                    continue
        for a, shp, s2, dt, m in sorted(rows):
            if abs(a - r["addr"]) < 0x40000:
                print(f"[l1_diag]   live {a:#x} {shp} shard {s2} {dt}{' (this stack)' if m else ''}", flush=True)
        print(f"[l1_diag] scanned {len(rows)} live L1 tensors", flush=True)
        try:
            v = ttnn.get_memory_view(ds.mesh, ttnn.BufferType.L1)
            print(f"[l1_diag] allocated per bank {v.total_bytes_allocated_per_bank} largest free "
                  f"{v.largest_contiguous_bytes_free_per_bank}", flush=True)  # fmt: skip
            for b in v.block_table:
                try:
                    a = (
                        int(b.get("address", b.get("addr", -1)), 0)
                        if isinstance(b.get("address"), str)
                        else int(b.get("address", -1))
                    )
                except Exception:  # noqa: BLE001
                    a = -1
                if a < 0 or abs(a - r["addr"]) < 0x8000:
                    print(f"[l1_diag]   block {dict(b)}", flush=True)
        except Exception as ex:  # noqa: BLE001
            print("[l1_diag] get_memory_view failed:", ex, flush=True)
    except Exception as ex:  # noqa: BLE001
        print("[l1_diag] failed:", ex, flush=True)


class DecodeStack:
    def __init__(self, mesh, B: int, state, *, cache_dir: str, layers=range(40), tiny: bool = False, probe=False,
                 moe_ids=None, verbose=True, head: bool = False, gdn_pos: bool | None = None,
                 ple_table=None, chain: int = 1, gdn_sel=None, head_dir: str | None = None,
                 mtp_head_dir: str | None = None, mtp_state=None):  # fmt: skip
        # chain > 1 (speculative verify, doc/SPEC_DESIGN.md): rows in chains of `chain` consecutive positions per user
        # (GDN chain mode + gdn_sel slot selector, QSA_CHAIN, PLE per-row ring). gdn_sel: int32 [1, 32] (read slot |
        # write slot << 16 per row); also usable with chain 1 (slot remap without copies)
        self.chain, self.gdn_sel = int(chain), gdn_sel
        if self.chain > 1 and gdn_sel is None:
            raise ValueError("DecodeStack: chain mode needs gdn_sel")
        # ple_table: an existing PleTable (DRAM n-gram table) to share, e.g. between the decode bucket stacks
        self.mesh, self.B, self.state, self.tiny = mesh, B, state, tiny
        # gdn_pos: GDN layers read the shared position tensor (idle slots, pos -1, keep their state); needs QSA layers'
        # DeviceState pos (state.shared_pos) and the PosSync program; default: on when the state has it
        self.gdn_pos = (getattr(state, "shared_pos", None) is not None) if gdn_pos is None else gdn_pos
        if self.gdn_pos and getattr(state, "shared_pos", None) is None:
            raise ValueError("gdn_pos needs the state's shared position tensor (a QSA layer in DeviceState(layers=))")
        _check_rpb(cache_dir, B)
        self.stream = GrStream(mesh, B, glue_cores(mesh, B, tiny))
        self.shared_pool = {}
        self.pools = {"gdn": {}, "qsa": {}}
        if os.environ.get("QMK_NO_POOL"):  # debug: no L1 sharing between layer programs (each its own scratch)
            self.pools = _NoPool()
        self.layers, self.handles, self.weights = list(layers), {}, {}
        self.load_s = self.build_s = 0.0
        self.tid = None
        self.programs = []  # in run order (layer 1: PLE, then the layer)
        self.ple_table = ple_table
        self.cache_dir, self.probe, self.moe_ids, self.verbose = cache_dir, probe, moe_ids, verbose
        # head_dir: the head's weight cache when it is not cache_dir's (the MTP drafter's head: its own final mixer,
        # tt/spec_mtp.py; default cache_dir)
        self.head_dir = head_dir or cache_dir
        # mtp_head_dir (speculative decoding, tt/spec_gen.py): the MTP drafter in the same stack, after the head:
        # programs pos, layers.., head, pos (again), layer 40, MTP head (weights from mtp_head_dir). Replayed in
        # segments (capture_segments / replay_seg): 0 = pos + layers, 1 = head, 2 = pos + layer 40, 3 = MTP head; the
        # host reads the stream (layer 39's / layer 40's output) after segments 0 / 2 and writes the MTP input rows
        # before segment 2. One resident stack:
        # its L1 pools and DeviceState (layer 40's KV in state.qsa[40]) are shared with the target
        self.mtp_head_dir = mtp_head_dir
        # mtp_state: a head_stage.DecodeState of the MTP head and its pos program (greedy rows of the drafter, apart
        # from the target's sampler rows); None: the target's state.decode
        self.mtp_state = mtp_state
        self.pools["ple"] = {}
        fns, keys = [], []
        self.pools["pos"] = {}
        if any(L in ATTN_LAYERS for L in self.layers):  # the step's first program: QSA positions from the decode rows
            fns.append(lambda ex: build_pos_program(mesh, B, state.decode.t, state.shared_pos, probe=probe, tiny=tiny,
                                                    l1_pool=self.pools["pos"], l1_extra=ex))  # fmt: skip
            keys.append(("pos", None))
        for L in self.layers:
            if L == PLE_LAYER:  # layer 1: the PLE program first
                fns.append(lambda ex, L=L: self._build(L, ex, ple=True))
                keys.append(("ple", L))
            fns.append(lambda ex, L=L: self._build(L, ex))
            keys.append(("layer", L))
        self.pools["head"] = {}
        self.head = None
        if head:  # the head program last (mixer -> LM head -> sample -> next embedding into the stream)
            fns.append(lambda ex: self._build("head", ex))
            keys.append(("head", None))
        if mtp_head_dir:
            if not head:
                raise ValueError("DecodeStack: the MTP programs follow the target head (head=True)")
            mdec = (mtp_state or state.decode).t
            fns.append(lambda ex: build_pos_program(mesh, B, mdec, state.shared_pos, probe=probe, tiny=tiny,
                                                    l1_pool=self.pools["pos"], l1_extra=ex))  # fmt: skip
            keys.append(("pos2", None))
            fns.append(lambda ex: self._build(40, ex))
            keys.append(("layer", 40))
            fns.append(lambda ex: self._build("mtp_head", ex))
            keys.append(("mtp_head", None))
        # two passes (layer.build_programs): every program's static CBs fit below every live L1 tensor
        # pass 2 of build_programs shows each program only the L1 tensors of the programs built before it, but the pools
        # of later program kinds (QSA, head) were allocated lower in pass 1: every program also sees every pool
        fns = [lambda ex, f=f: f(lambda: ex() + self._pool_tensors()) for f in fns]
        if not isinstance(self.pools, _NoPool) and not os.environ.get("QMK_KIND_POOLS"):
            for pool in self.pools.values():  # large scratch shared by every program kind (use_l1_pool)
                pool["__shared__"] = self.shared_pool
        # QMK_ARENA=1: that scratch as byte slices of one L1 arena (layer.L1Arena: max over programs, not the sum over
        # distinct shapes); default on from B 16 (B 16 / 32 fit only with it; B 1 / 16 tie gates PASS, t70)
        self.arena = None
        if not isinstance(self.pools, _NoPool) and os.environ.get("QMK_ARENA", "1" if B >= 16 else "0") == "1":
            self.arena = L1Arena(mesh)
            for pool in self.pools.values():
                pool["__arena__"] = self.arena
        hs = build_programs(fns, between=self.arena.allocate if self.arena is not None else None)
        if self.arena is not None and verbose:
            print(f"[arena] {self.arena.size} B per core at {self.arena.address()}", flush=True)
            if os.environ.get("QMK_ARENA_MAP"):  # the largest programs' slices
                print("[arena] kept out (> 4 KB, QMK_ARENA_INCLUDE=dtype:RxC to put in): " + ", ".join(
                    f"{d}:{rc} x{sorted(n)}" for (d, rc), n in sorted(self.arena.small.items())), flush=True)  # fmt: skip
                big = sorted(self.arena.progs.values(), key=lambda v: -(v[-1][0] + v[-1][1]))
                seen = set()
                for v in big:
                    k = tuple((x[1], x[4]) for x in v)
                    if k in seen or len(seen) >= 4:
                        continue
                    seen.add(k)
                    print(
                        f"[arena] program {v[-1][0] + v[-1][1]} B: "
                        + ", ".join(f"{n}B {sh} {dt} x{nc}" for _, n, nc, sh, dt in v),
                        flush=True,
                    )
        self.keys = keys  # (kind, L) per program, in run order
        if os.environ.get("QMK_CB_MAP"):  # per program: the core with the highest static CB end and its largest CBs
            seen = set()
            for (kind, L), h in zip(keys, hs):
                b = getattr(h, "b", None) or h.prog.b
                cores = set().union(*(set(r["cores"]) for r in b.cb_reqs.values()))
                c = max(cores, key=b.cb_bytes)
                sig = (kind, b.cb_bytes(c))
                if sig in seen:
                    continue
                seen.add(sig)
                top = sorted(((b._cb_page(r) * r["pages"], k) for k, r in b.cb_reqs.items()
                              if r["tensor"] is None and tuple(c) in r["cores"]), key=lambda x: x[0], reverse=True)[:8]  # fmt: skip
                print(f"[cbmap] {kind}{'' if L is None else L} core {c}: end {b._l1_base() + b.cb_bytes(c)} "
                      f"(base {b._l1_base()}); " + ", ".join(f"{k} {n}" for n, k in top), flush=True)  # fmt: skip
        if os.environ.get("QMK_L1_MAP"):
            for (kind, L), h in zip(keys, hs):
                for t in h.prog.io:
                    try:
                        mc = t.memory_config()
                        if mc.buffer_type != ttnn.BufferType.L1:
                            continue
                        sh = mc.shard_spec
                        print(f"[l1map] {kind}{'' if L is None else L} addr {int(t.buffer_address())} "
                              f"shard {list(sh.shape) if sh else None} {t.dtype} cores {sh.grid if sh else None}",
                              flush=True)  # fmt: skip
                    except Exception:  # noqa: BLE001  (not a device tensor)
                        pass
        for (kind, L), h in zip(keys, hs):
            self.programs.append(h.prog)
            if kind == "pos":
                self.pos_handle = h
            elif kind == "head":
                self.head = h
            elif kind == "pos2":
                self.pos2_handle = h
            elif kind == "mtp_head":
                self.mtp_head = h
            elif kind == "ple":
                self.ple_handle = h
                # the prefilled conv ring; pos: each slot's next-token position (the sfpu glue rotates the rings onto
                # its step counter)
                set_ring(h.ple, state.ple_rings, pos=[int(p) for p in state.pos[0, : len(state.ple_rings)]])
            else:
                self.handles[L] = h

    def _pool_tensors(self) -> list:
        """the pooled L1 tensors of every program kind"""
        if isinstance(self.pools, _NoPool):
            return []
        out = [t for pool in self.pools.values() for k, t in pool.items() if k not in ("__shared__", "__arena__")]
        if self.arena is not None:
            out.append(self.arena.base())
        return out + list(self.shared_pool.values())

    def _build(self, L, l1_extra, ple=False):
        mesh, B, state, tiny, probe = self.mesh, self.B, self.state, self.tiny, self.probe
        t0 = time.time()
        src = {"head": (self.head_dir, "head"), "mtp_head": (self.mtp_head_dir, "head")}.get(L, (self.cache_dir, L))
        lw = load_layer(mesh, src[0], src[1], batch=B)
        t1 = time.time()
        W = lw.weights.layer_weights() if L not in ("head", "mtp_head") else None
        with lw.inject():
            if L in ("head", "mtp_head"):
                dec = (self.mtp_state or state.decode) if L == "mtp_head" else state.decode
                h = build_head_program(mesh, B, self.stream, dec, lw, probe=probe, tiny=tiny,
                                       l1_pool=self.pools["head"], l1_extra=l1_extra)  # fmt: skip
            elif ple:
                if self.ple_table is None:
                    self.ple_table = PleTable(mesh)
                pd = dict(
                    table=self.ple_table,
                    state=state.decode,
                    w=lw.weights.ple,
                    ring_tiles=int(os.environ.get("QMK_PLE_RING", 0)) or None,
                    chain=self.chain if self.chain > 1 else 0,
                )  # deeper PLE weight ring (experiment)
                h = build_ple_program(mesh, B, self.stream, pd, probe=probe, tiny=tiny, l1_pool=self.pools["ple"],
                                      l1_extra=l1_extra)  # fmt: skip
            elif L in ATTN_LAYERS:
                h = build_qsa_layer(mesh, W, B, self.stream, state.qsa[L], num_blocks=state.num_blocks,
                                    max_blocks=state.max_blocks, max_pos=state.max_pos, probe=probe, tiny=tiny,
                                    moe_ids=self.moe_ids, l1_pool=self.pools["qsa"], l1_extra=l1_extra,
                                    chain=self.chain)  # fmt: skip
            else:
                gst = GdnLayerState(GdnStage(mesh, W.params), *state.gdn[L])
                h = build_gdn_layer(mesh, W, B, self.stream, gst, probe=probe, tiny=tiny, moe_ids=self.moe_ids,
                                    l1_pool=self.pools["gdn"], l1_extra=l1_extra,
                                    pos_t=state.shared_pos if self.gdn_pos else None, chain=self.chain,
                                    sel_t=self.gdn_sel)  # fmt: skip
        h.weights = lw  # keeps the layer's device weights alive with the program
        self.load_s += t1 - t0
        self.build_s += time.time() - t1
        if self.verbose:
            print(f"[decode] {'PLE' if ple else 'layer'} {L}: weights {t1 - t0:.1f} s, build {time.time() - t1:.1f} s",
                  flush=True)  # fmt: skip
        return h

    def set_input(self, tokens, embed):
        """the step's input stream from host tokens (after a host reload of TOK; in a running loop the head's _Embed
        writes it): r = embed[tok] repeated over the 4 branches (reference/model.py embed_stream). embed: [VOCAB, 2048]
        host table (bf16 / fp32); tokens: B ids"""
        import torch

        x = embed[torch.as_tensor(list(tokens), dtype=torch.long)].float()
        self.stream.set(x.repeat(1, 4))

    def reset_ple(self):
        """re-apply the state's PLE rings (after DeviceState.load_prefilled again): ring rows + step counter"""
        h = getattr(self, "ple_handle", None)
        if h is not None:
            st = self.state
            set_ring(h.ple, st.ple_rings, pos=[int(p) for p in st.pos[0, : len(st.ple_rings)]])

    # ---------------------------------------------------------------------------------------------- L1 park / restore
    def l1_tensors(self) -> list:
        """every L1 tensor the stack's programs use (programs' io, deduplicated; the pools are shared between programs).
        keep_shared (set by the generator with several decode buckets): not the all-reduce lanes' sync block
        (far_stage._SYNC), which every program of every stack shares (monotonic counters): it stays resident"""
        out, seen = [], set()
        if getattr(self, "keep_shared", False):
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage

            seen |= {id(t) for t in far_stage._SYNC.values()}
        for p in self.programs:
            for t in p.io:
                try:
                    if t.memory_config().buffer_type != ttnn.BufferType.L1 or id(t) in seen:
                        continue
                except Exception:  # noqa: BLE001  (not a device tensor)
                    continue
                seen.add(id(t))
                out.append(t)
        # the L1 arena (QMK_ARENA, B >= 16) is in no program's io (programs use slices of it by address): with several
        # bucket stacks it is parked too, else a parked B 16 stack's arena holds L1 the B 32 stack's restore needs
        # (served max 32 + bucket 16: "restore_l1: could not place a tensor at 0x16f580")
        if getattr(self, "park_arena", False) and self.arena is not None:
            a = self.arena.base()
            if a is not None and id(a) not in seen:
                out.append(a)
        return out

    def park_l1(self, save: bool = True):
        """free every L1 tensor of the stack (prefill needs the L1). save: keep the contents that persist across steps
        on the host (the stream r / mm, every small tensor <= 4 KB per shard: counters such as the PLE ring step, and
        every tensor that is not pooled scratch, any size; the large pooled ones are per-step scratch). restore_l1() re-allocates them at the same addresses (the captured trace
        and the programs' runtime args stay valid)."""
        import time as _t

        assert getattr(self, "_parked", None) is None, "already parked"
        t0 = _t.time()
        ts = self.l1_tensors()
        keep_ids = {id(self.stream.r)} | (
            {id(self.stream.mm)} if getattr(self.stream, "mm", None) is not None else set()
        )
        # every L1 tensor that is not pooled scratch (layer.use_l1_pool: per-step, rewritten before it is read) is
        # persistent and saved whatever its size: L1-resident weights (PLE glue weights below TR 8), the all-reduce
        # lanes' buffers, rings / state kept across steps. QWEN4_PARK_SAVE_ALL=1: save every tensor (test switch)
        pooled = {id(t) for t in self._pool_tensors()}
        save_all = os.environ.get("QWEN4_PARK_SAVE_ALL") == "1"
        park_dev = (
            os.environ.get("QWEN4_PARK_DEV", "1") == "1"
        )  # default on: results/pdev1 (e2e tokens equal, served guard ok)
        recs = []
        for t in ts:
            mc = t.memory_config()
            shard = mc.shard_spec.shape if mc.shard_spec is not None else None
            try:
                sb = int(shard[0]) * int(shard[1]) * int(t.element_size()) if shard is not None else 1 << 30
            except Exception:  # noqa: BLE001  (block-float: no element size; never small state)
                sb = 1 << 30
            persist = id(t) in keep_ids or sb <= 4096 or id(t) not in pooled or save_all
            if os.environ.get("QMK_PARK_OLD"):  # test only: the pre-556291403ab rule (r / mm and <= 4 KB), to show
                persist = id(t) in keep_ids or sb <= 4096  # the park test catches a lost persistent tensor
            # QWEN4_PARK_DEV=1: persistent contents parked in a DRAM copy on the device (no host round trip; restore
            # copies them back into the re-placed L1 tensor)
            dcopy = _l1_image(self.mesh, t, park=True) if save and persist and park_dev else None
            host = ttnn.from_device(t) if save and persist and dcopy is None else None
            if save and persist and sb > 4096 and os.environ.get("QMK_PARK_LIST"):
                print(f"[park] saved {list(t.shape)} {t.dtype} shard {list(shard) if shard else None}"
                      f"{' (pooled)' if id(t) in pooled else ''}", flush=True)  # fmt: skip
            recs.append(dict(old=t, addr=int(t.buffer_address()), spec=(t.shape, t.dtype, t.layout, mc, t.tile),
                             host=host, dev=dcopy, tspec=t.spec))  # fmt: skip
        ttnn.synchronize_device(self.mesh)
        for r in recs:
            ttnn.deallocate(r["old"], force=True)
        self._parked = recs
        self.park_s = _t.time() - t0
        return self.park_s

    def restore_l1(self):
        """re-allocate the parked tensors at their old addresses (highest first, fillers where the allocator would
        place one higher; asserts every address), copy the saved contents back and point every reference of the stack
        (programs' io, stages, handles, the stream) at the new tensors"""
        import time as _t

        recs = self._parked
        assert recs is not None, "not parked"
        t0 = _t.time()
        fillers, new = [], {}
        core0 = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])

        def filler(nbytes, grid=None):
            # grid: the tensor's own cores (a one-core filler may not land in the gap the tensor's allocation skipped)
            spec = ttnn.ShardSpec(grid or core0, [1, nbytes // 4], ttnn.ShardOrientation.ROW_MAJOR)
            mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, spec)
            return ttnn.allocate_tensor_on_device(ttnn.Shape([1, nbytes // 4]), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT,
                                                  self.mesh, mc)  # fmt: skip

        prof = os.environ.get("QWEN4_RESTORE_PROF", "0") == "1"
        zcache = os.environ.get("QWEN4_RESTORE_ZERO_CACHE", "0") == "1"
        nozero = os.environ.get("QWEN4_RESTORE_NOZERO", "0") == "1"
        # QWEN4_RESTORE_DEVZERO=1: scratch of a plain dtype (zeros are all-zero bytes) is allocated at its address and
        # zeroed on the device (l1_image dir 2) instead of a host zeros tensor uploaded (same contents)
        devzero = os.environ.get("QWEN4_RESTORE_DEVZERO", "1") == "1"  # default on (results/gxd1; 0 reverts)
        zdt = (ttnn.float32, ttnn.bfloat16, ttnn.uint32, ttnn.int32, ttnn.uint16)
        pt = dict(
            zeros=0.0,
            place=0.0,
            place_sync=0.0,
            retries=0,
            fillers=0,
            n=len(recs),
            zero_hits=0,
            scratch_n=sum(1 for r in recs if r["host"] is None and r.get("dev") is None),
        )
        if prof:  # bytes per chip of scratch (zeros) vs persistent (saved contents) uploads

            def _nb(r):
                try:
                    return int(math.prod(r["spec"][0])) * (
                        4 if r["spec"][1] in (ttnn.float32, ttnn.uint32, ttnn.int32) else 2
                    )
                except Exception:  # noqa: BLE001
                    return 0

            pt["scratch_kb"] = sum(_nb(r) for r in recs if r["host"] is None and r.get("dev") is None) // 1024
            # the decode L1 floor: a prefill that kept the stack resident would need every static CB below it
            pt["lowest_addr"] = min(r["addr"] for r in recs) if recs else 0
            pt["lowest_persist_addr"] = min(
                (r["addr"] for r in recs if (r["host"] is not None or r.get("dev") is not None)), default=0
            )
            pt["persist_kb"] = sum(_nb(r) for r in recs if (r["host"] is not None or r.get("dev") is not None)) // 1024
        for r in sorted(recs, key=lambda r: -r["addr"]):
            shape, dt, lay, mc, tile = r["spec"]
            t1 = _t.time()
            # QWEN4_RESTORE_NOZERO=1: scratch (pooled, written before it is read each step) is only allocated at its
            # address (same TensorSpec), not uploaded: its contents are whatever the L1 holds, as after any step
            dcopy = r.get("dev")
            alloc_only = r["host"] is None and dcopy is None and nozero
            dz = (r["host"] is None and dcopy is None and not nozero and devzero and dt in zdt
                  and mc.shard_spec is not None and mc.buffer_type == ttnn.BufferType.L1)  # fmt: skip
            alloc_only = alloc_only or dz
            if alloc_only or dcopy is not None:
                pass
            elif r["host"] is None:  # scratch: zeros with the same tile / dtype
                # QWEN4_RESTORE_ZERO_CACHE=1: the same host zeros across park / restore cycles (same contents uploaded)
                zkey = (
                    id(self.mesh),
                    tuple(int(x) for x in shape),
                    str(dt),
                    str(lay),
                    str(tile) if tile is not None else None,
                )
                if zcache and zkey in _ZERO_HOST:
                    r["host"] = _ZERO_HOST[zkey]
                    pt["zero_hits"] += 1
                else:
                    tdt = torch.int32 if dt in (ttnn.uint32, ttnn.int32) else torch.float32
                    kw = dict(tile=tile) if lay == ttnn.TILE_LAYOUT and tile is not None else {}
                    r["host"] = ttnn.from_torch(torch.zeros(list(shape), dtype=tdt), dtype=dt, layout=lay,
                                                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), **kw)  # fmt: skip
                    if zcache:
                        _ZERO_HOST[zkey] = r["host"]
            t2 = _t.time()
            pt["zeros"] += t2 - t1
            for _ in range(int(os.environ.get("QWEN4_RESTORE_TRIES", 256))):
                if alloc_only or dcopy is not None:  # (a parked image is copied in once the address is right)
                    t = ttnn.allocate_tensor_on_device(r["tspec"], self.mesh)
                else:
                    t = ttnn.to_device(r["host"], self.mesh, memory_config=mc)
                a = int(t.buffer_address())
                r.setdefault("tried", []).append(a)
                if a == r["addr"]:
                    break
                if a < r["addr"]:
                    ttnn.deallocate(t, force=True)
                    _l1_diag(r, self)
                    raise RuntimeError(f"restore_l1: L1 at {r['addr']:#x} is taken (got {a:#x}): free every L1 buffer "
                                       "allocated after park_l1() first")  # fmt: skip
                pt["retries"] += 1
                if len(r["tried"]) > 1 and r["tried"][-2] == a:
                    # the gap filler went elsewhere: a is a hole that fits this tensor but not the filler (holes
                    # between other stacks' resident blocks, buckets at B 32: bk_t32e): the tensor plugs it itself
                    fillers.append(t)
                    continue
                ttnn.deallocate(t, force=True)
                fillers.append(filler(a - r["addr"]))
            else:
                _l1_diag(r, self)
                raise RuntimeError(
                    f"restore_l1: could not place a tensor at {r['addr']:#x} (got "
                    f"{[hex(x) for x in r['tried'][:6]]} .. {[hex(x) for x in r['tried'][-3:]]})"
                )
            new[id(r["old"])] = t
            if dcopy is not None:
                _l1_image(self.mesh, t, park=False)
                r["dev"] = None
            elif dz:
                _l1_image(self.mesh, t, park="zero")
                pt["devzero"] = pt.get("devzero", 0) + 1
            self._diag_new = new
            pt["place"] += _t.time() - t2
        pt["fillers"] = len(fillers)
        # the all-reduce lanes' sync blocks are found through far_stage._SYNC by every later build (other bucket
        # stacks): a restored block replaces its dict entry too, else the dict keeps the freed tensor (a later stack's
        # programs would sync on a freed address, and the restored copy is parked as if it were the stack's own)
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk import far_stage

        for k, v in list(far_stage._SYNC.items()):
            if id(v) in new:
                far_stage._SYNC[k] = new[id(v)]
        if prof:  # separate the async uploads from the rest
            t2s = _t.time()
            ttnn.synchronize_device(self.mesh)
            pt["place_sync"] = _t.time() - t2s
        t3 = _t.time()
        for f in fillers:
            ttnn.deallocate(f, force=True)
        # the trace-allocation tracker flags buffers allocated while a trace exists; these ARE the trace's own buffers
        # (every address asserted equal to the one captured above), so they are deregistered from its accounting
        from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

        for t in new.values():
            acknowledge_corruptible(t)
        t4 = _t.time()
        # QWEN4_RESTORE_FAST=1: swap only the references found by the last full walk (each checked by identity and by
        # refcount, else a full walk) and rebuild the CB descriptors once per program, only for programs with a CB bound
        # to a restored tensor. QWEN4_RESTORE_FAST_CHECK=1: then also run the full walk and the full rebind check
        fast = os.environ.get("QWEN4_RESTORE_FAST", "1") == "1"  # default on: restore_park4 + b32_served
        if fast:
            self._parked = None  # not a place: the next park's recs are new dicts
            pt["ref_walk"] = self._swap_refs_fast(recs, new)
        else:
            _swap_refs(self, new)
        t5 = _t.time()
        if fast:
            pt["rebound"] = self._rebind_cbs(only=new)
        else:
            self._rebind_cbs()
        t5c = _t.time()
        if fast and os.environ.get("QWEN4_RESTORE_FAST_CHECK", "0") == "1":
            left = _swap_refs(self, new, record=True)
            assert (
                not left
            ), f"restore_l1 fast: {len(left)} references to parked tensors left by the ref map: {left[:4]}"
            nid = {id(t) for t in new.values()}
            for p in self.programs:
                if not getattr(p, "_rebound", False):
                    bad = [k for k, r in p.b.cb_reqs.items() if r["tensor"] is not None
                           and not isinstance(r["tensor"], str) and id(r["tensor"]) in nid]  # fmt: skip
                    assert not bad, f"restore_l1 fast: program skipped by rebind has CBs on restored tensors: {bad}"
            pt["fast_check"] = "ok"
        t6 = _t.time()
        self._parked = None
        ttnn.synchronize_device(self.mesh)
        self.restore_s = _t.time() - t0
        if prof:
            pt.update(
                dealloc_ack=t4 - t3,
                swap_refs=t5 - t4,
                rebind_cbs=t5c - t5,
                fast_check_s=t6 - t5c,
                sync=_t.time() - t6,
                total=self.restore_s,
            )
            print("[restore_l1] " + " ".join(f"{k} {v * 1e3:.1f}ms" if isinstance(v, float) else f"{k} {v}"
                                             for k, v in pt.items()), flush=True)  # fmt: skip
        return self.restore_s

    def _rebind_cbs(self, only=None):
        """the CBs bound to sharded tensors (ttnn.cb_descriptor_from_sharded_tensor) hold the tensor's buffer: after a
        park the descriptors point at the freed buffers; rebuild every program's CB descriptors from its builder (whose
        cb_reqs now hold the restored tensors, same addresses) into a fresh MeshProgramDescriptor.
        only (dict old id -> restored tensor): rebuild only the programs with a CB (any role: every cb_reqs entry)
        bound to a restored tensor, the descriptors built once per program; returns the number rebuilt"""
        nid = {id(t) for t in only.values()} if only is not None else None
        # QWEN4_RESTORE_LAZY_CB (default on since rel_lazy: TTFT -60 ms, served_check ALL PASS; 0 reverts; with only): mark the programs instead; MkProgram.run() rebuilds a marked program's
        # descriptors before its next launch. Decode replays its trace (no launch, the trace's commands hold the
        # addresses, which restore_l1 asserts equal), so the served path pays the rebuild only at a re-capture
        lazy = nid is not None and os.environ.get("QWEN4_RESTORE_LAZY_CB", "1") == "1"
        n = 0
        for p in self.programs:
            b = p.b
            if nid is not None:
                p._rebound = any(r["tensor"] is not None and not isinstance(r["tensor"], str) and id(r["tensor"]) in nid
                                 for r in b.cb_reqs.values())  # fmt: skip
                if not p._rebound:
                    continue
                if lazy:
                    p._cb_dirty = True
                    n += 1
                    continue
            cbs = b._cb_descriptors() if nid is not None else None
            mpd = ttnn.MeshProgramDescriptor()
            for chip in range(b.chips):
                m = ttnn.MeshCoordinate(chip // int(b.mesh.shape[1]), chip % int(b.mesh.shape[1]))
                rng = ttnn.MeshCoordinateRange(m, m)
                pd = p.mpd[rng]
                pd.cbs = cbs if cbs is not None else b._cb_descriptors()
                mpd[rng] = pd
            p.mpd = mpd
            n += 1
        return n

    def _swap_refs_fast(self, recs, new):
        """swap the references of each parked tensor at the places the last full walk found them. Used only when every
        place still holds that tensor and the tensor has no other reference than at the last walk (refcount), else a
        full walk (which records the places for the next restore): a rebuilt program, a new bucket or any new holder
        changes the refcount. Not caught: between two restores one recorded holder dropped and a new one added (same
        refcount): that holder keeps the freed tensor. QWEN4_RESTORE_FAST_CHECK=1 catches it (served checks run with it
        once). Returns 1 if a full walk ran, else 0"""
        import sys

        # the refcount of r["old"] here: the rec dict, getrefcount's argument, the places (self._parked is cleared by
        # the caller first, so the recs are not a place); other = the rest, which must not change between restores
        assert getattr(self, "_parked", None) is None
        rmap = getattr(self, "_ref_map", None)
        ok = rmap is not None and len(rmap) == len(recs)
        # places are (list or dict, key): an attribute place is its object's __dict__ (vars) and the name, so the
        # checks and swaps are plain subscripts (the attribute form cost ~7.7 ms per restore, srv_short3)
        if ok:
            for r, (locs, other) in zip(recs, rmap):
                if sys.getrefcount(r["old"]) - len(locs) != other:
                    ok = False
                    break
                o = r["old"]
                for c, k in locs:
                    if c[k] is not o:
                        ok = False
                        break
                del o
                if not ok:
                    break
        if ok:
            for r, (locs, _) in zip(recs, rmap):
                t = new[id(r["old"])]
                for c, k in locs:
                    c[k] = t
            return 0
        before = [sys.getrefcount(r["old"]) for r in recs]
        found = _swap_refs(self, new, record=True)
        by = {}
        for c, k, oid in found:
            by.setdefault(oid, []).append((vars(c), str(k)) if isinstance(k, _Attr) else (c, k))
        self._ref_map = [(by.get(id(r["old"]), []), rc - len(by.get(id(r["old"]), []))) for r, rc in zip(recs, before)]
        return 1

    def run(self):
        """every layer program once (host dispatch, no sync)"""
        for p in self.programs:
            p.run()

    def capture(self):
        """capture the layer programs as one trace (the programs must have run once: compiled, cached)"""
        if self.tid is not None:
            ttnn.release_trace(self.mesh, self.tid)
        self.tid = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        try:
            self.run()
        finally:
            ttnn.end_trace_capture(self.mesh, self.tid, cq_id=0)

    def replay(self, blocking=False):
        ttnn.execute_trace(self.mesh, self.tid, cq_id=0, blocking=blocking)

    # ---- segments (mtp_head_dir): 0 = pos + layers, 1 = target head, 2 = pos + layer 40, 3 = MTP head
    def segments(self) -> list:
        kinds = [k for k, _ in self.keys]
        ih, ip, im = kinds.index("head"), kinds.index("pos2"), kinds.index("mtp_head")
        # 0 target layers, 1 head, 2 the MTP pos program, 3 layer 40, 4 the MTP head
        P = self.programs
        return [P[:ih], P[ih:ip], P[ip : ip + 1], P[ip + 1 : im], P[im:]]

    def run_seg(self, i: int):
        for p in self.segments()[i]:
            p.run()

    def capture_segments(self):
        """one trace per segment (the programs must have run once)"""
        for t in getattr(self, "seg_tids", None) or []:
            ttnn.release_trace(self.mesh, t)
        self.seg_tids = []
        for i in range(len(self.segments())):
            t = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            try:
                self.run_seg(i)
            finally:
                ttnn.end_trace_capture(self.mesh, t, cq_id=0)
            self.seg_tids.append(t)

    def replay_seg(self, i: int, blocking=False):
        ttnn.execute_trace(self.mesh, self.seg_tids[i], cq_id=0, blocking=blocking)

    def release(self):
        if self.tid is not None:
            ttnn.release_trace(self.mesh, self.tid)
            self.tid = None
        for t in getattr(self, "seg_tids", None) or []:
            ttnn.release_trace(self.mesh, t)
        self.seg_tids = []


_IMG = {}  # QWEN4_PARK_DEV: (mesh, L1 address, shard bytes, grid) -> (DRAM image tensor, {dir: program descriptor})


def _l1_image(mesh, t, park):  # park: True (L1 -> image), False (image -> L1), "zero" (zero the shards)
    """QWEN4_PARK_DEV: copy an L1-sharded tensor's raw shard bytes to (park) / from (restore) a persistent DRAM image on
    the device (kernels/gen/l1_image.cpp, no CBs). Returns True when done, None for a tensor it does not handle
    (not sharded): the caller falls back to the host copy"""
    mc = t.memory_config()
    if mc.shard_spec is None or mc.buffer_type != ttnn.BufferType.L1:
        return None
    sh, sw = (int(v) for v in mc.shard_spec.shape)
    if t.layout == ttnn.TILE_LAYOUT:
        th, tw = (int(v) for v in t.tile.tile_shape)
        pages = (sh // th) * (sw // tw)
    else:
        pages = sh
    nb = pages * int(t.spec.compute_page_size_bytes())
    pg = -(-nb // 64) * 64
    grid = mc.shard_spec.grid
    g = mesh.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    addr = int(t.buffer_address())
    if park == "zero":
        key = (id(mesh), addr, nb, str(grid), "zero")
        prog = _IMG.get(key)
        if prog is None:
            from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source

            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "gen", "l1_image.cpp")),
                source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=grid, compile_time_args=[],
                runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[addr, 0, nb, pg, 2, gx], defines=[],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            prog = _IMG[key] = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[])
        ttnn.generic_op([t, t], prog)
        return True
    key = (id(mesh), addr, nb, str(grid))
    ent = _IMG.get(key)
    if ent is None:
        img = ttnn.empty([gx * gy, pg // 4], ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
        ent = _IMG[key] = (img, {})
    img, progs = ent
    d = 0 if park else 1
    if d not in progs:
        from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR, inline_source

        kd = ttnn.KernelDescriptor(
            kernel_source=inline_source(os.path.join(MODEL_DIR, "kernels", "gen", "l1_image.cpp")),
            source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE, core_ranges=grid, compile_time_args=[],
            runtime_args=ttnn.RuntimeArgs(), common_runtime_args=[addr, int(img.buffer_address()), nb, pg, d, gx],
            defines=[], config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                                 noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
        progs[d] = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=[])
    ttnn.generic_op([t, img] if park else [img, t], progs[d])
    return True


_ZERO_HOST = {}  # QWEN4_RESTORE_ZERO_CACHE: host zero tensors of parked scratch, by (shape, dtype, layout, tile)


class _Attr(str):
    """an attribute name in a ref map (vs a dict key)"""


def _swap_refs(root, new: dict, record: bool = False):
    """replace every reference to an old tensor (by id) with its new one, in the objects reachable from root: lists,
    dicts and the attributes of this package's objects (programs, builders, stages, handles, the stream).
    record: return the places replaced, [(container, key, old id)]"""
    found = []
    seen = set()
    stack = [root]
    while stack:
        o = stack.pop()
        if id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, list):
            for i, v in enumerate(o):
                if id(v) in new:
                    found.append((o, i, id(v)))
                    o[i] = new[id(v)]
                else:
                    stack.append(v)
        elif isinstance(o, dict):
            for k, v in list(o.items()):
                if id(v) in new:
                    found.append((o, k, id(v)))
                    o[k] = new[id(v)]
                else:
                    stack.append(v)
        elif isinstance(o, tuple):
            stack.extend(o)
        elif hasattr(o, "__dict__") and type(o).__module__.startswith(
            ("models.autoports.qwen_qwen4_35b_a3b", "__main__")
        ):
            for k, v in list(vars(o).items()):
                if id(v) in new:
                    found.append((o, _Attr(k), id(v)))
                    setattr(o, k, new[id(v)])
                else:
                    stack.append(v)
    return found if record else None
