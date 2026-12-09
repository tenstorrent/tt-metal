# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""In-column expert replicas for the decode MoE (``DSV41_MOE_RC=R``, default 0 = off).

Every chip gets R extra expert slots (12 + R). A slot holds a copy of a hot expert whose home chip is another chip of
the SAME mesh column. Replica slot j of chip c has the expert id 384 + c * R + j in the expert mapping, so the
ascending mapping walk of moe_compute's tilize puts it at local slot 12 + j.

Per round and layer, ``rc_choice`` runs between the dispatch and moe_compute. It reads the dispatch's all-gathered ids
of the column (identical on its four chips) and sends every replicated active expert whole to the copy on the less
loaded chip (load = sum of ceil(rows / 32) over a chip's active experts; base load = the non-replicated experts; the
replicated ones in ascending id, ties stay home). A moved expert's ids are renamed to the replica id. moe_compute then
runs it from the replica slot. Its output lands in the same top-k slot, because the combine places rows by the k that
tilize recorded. moe_tail reads the router's own (unrenamed) ids, and its column mask is unchanged, since replicas stay
in the column. The result is bit-exact: same weight bits, same rows, same slot sums.

The choice is made after the dispatch, so every chip that may run a token's expert must receive the token.
``DSV41_MOE_RC_DISPATCH`` picks how:
- ``bcast`` (default): BROADCAST inside the column (every chip of the column receives every token of the column).
- ``sparse``: the default sparse dispatch with a per-layer dispatch mapping whose entry for a replicated expert is
  0x5RCC (home chip CC, R = mask of the column rows that hold a copy): the dispatch sends the token to its home chip and
  to the replica chip (all_to_all_dispatch_metadata's sparse bidirectional writer). The chip that runs the expert after
  the choice always holds the token, and moe_compute / moe_tail keep the plain mapping, so the result is unchanged.

``DSV41_MOE_RC_CHOICE`` picks where the choice is made:
- ``op`` (default): the ``rc_choice`` op above, between the dispatch and moe_compute.
- ``tilize``: inside moe_compute's tilize cores, no separate op and no renamed ids. moe_compute gets a per-layer
  mapping with one extra page, the choice table (``Plan.cmp_page``; layout in moe_compute's
  kernels/tilize_rc_choice.hpp). Every tilize core counts the group's ids while it scans them and records the tokens of
  an expert with a copy in both the home and the copy slot. The drain core makes rc_choice's choice from the summed
  counts and drops the losing slot's token list. The kept list has the tokens and k of the renamed path, so the result
  is the same bit-exact one.

Weights: ``build_weights`` turns the 12-slot tensors of a layer (cache upload, unchanged) into 12 + R slots on the
device. The home slots are copied chip-locally. A replica slot is copied from a column-rotated upload of the same
cache file (per-device host shards permuted, no repacking). No new disk cache.

Replica table: ``DSV41_MOE_RC_TABLE`` = npz with ``rep_r{R}`` [40, 384] int (replica chip of the expert in that
layer, -1 = none; same column as the expert's home chip, at most R per chip).
"""

import os
from pathlib import Path

import numpy as np
import torch

import ttnn

KDIR = str(Path(__file__).resolve().parent / "moe_rc_kernels")
E_ALL, ROWS, COLS, EPC = 384, 4, 8, 12
W_TAB = 576  # u16 entries of one layer's choice table page (rc_choice.cpp layout)
T_LUT, T_HOME, T_REP, T_ENT = 16, 400, 448, 496
ENT_W = 4  # u16 per replica entry (li, replica row, replica id, 0): two aligned u32 words for the kernel
C_HDR = 32  # u16 header of the tilize choice table page (tilize_rc_choice.hpp kTableHeader)
PR_WORDS = 64  # u32 words of one chip's slot-pair page (rc_copy.cpp)


def rc_R():
    return int(os.environ.get("DSV41_MOE_RC", "0") or 0)


def enabled():
    return rc_R() > 0


def dispatch_mode():
    """DSV41_MOE_RC_DISPATCH: bcast (BROADCAST in the column, default) or sparse (home + replica chips only)"""
    v = os.environ.get("DSV41_MOE_RC_DISPATCH", "bcast") or "bcast"
    assert v in ("bcast", "sparse"), v
    return v


def choice_mode():
    """DSV41_MOE_RC_CHOICE: op (the rc_choice op, default) or tilize (inside moe_compute's tilize cores)"""
    v = os.environ.get("DSV41_MOE_RC_CHOICE", "op") or "op"
    assert v in ("op", "tilize"), v
    return v


def minmax_rule():
    """DSV41_MOE_RC_MINMAX=1 (default 0, tilize choice only): the tilize cores pick the home / copy choice that minimises
    the column's busiest chip (exact search, tilize_rc_choice.hpp refine()) instead of the greedy rule; bit-exact either way
    """
    return os.environ.get("DSV41_MOE_RC_MINMAX", "0") == "1"


def layers():
    """DSV41_MOE_RC_LAYERS ("0-36", "0-9,20-29"; default every layer): the layers that get replicas (DRAM fit)"""
    v = os.environ.get("DSV41_MOE_RC_LAYERS", "").strip()
    if not v:
        return None
    out = set()
    for part in v.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def seq_chip(e):
    """chip (row * 8 + column) of expert e under the sequential map"""
    return ((e % 48) // EPC) * COLS + e // 48


class Plan:
    """replica layout of every layer: rep [L, 384] replica chip or -1"""

    def __init__(self, rep, R):
        rep = np.asarray(rep, dtype=np.int64)
        self.R, self.L = int(R), rep.shape[0]
        self.rep = rep
        self.slot_src = {}  # (layer, chip, j) -> expert
        for l in range(self.L):
            per = {}
            for e in np.where(rep[l] >= 0)[0]:
                c = int(rep[l, e])
                h = seq_chip(int(e))
                assert c % COLS == h % COLS and c != h, (l, int(e), c, h)
                per.setdefault(c, []).append(int(e))
            for c, es in per.items():
                assert len(es) <= self.R, (l, c, es)
                for j, e in enumerate(sorted(es)):
                    self.slot_src[(l, c, j)] = e

    @staticmethod
    def load(path, R):
        z = np.load(path)
        return Plan(z[f"rep_r{R}"], R)

    def gid(self, chip, j):
        return E_ALL + chip * self.R + j

    def mapping(self):
        """expert id -> chip, 384 + 32 R entries"""
        return [seq_chip(e) for e in range(E_ALL)] + [c for c in range(ROWS * COLS) for _ in range(self.R)]

    def disp_mapping(self, l, mode="rc"):
        """the dispatch's expert -> chip entries of layer l (384 + 32 R): plain = mapping(); rc = 0x5RCC for a replicated
        expert (its home chip CC and the row bit of its replica chip); all = 0x5FCC for every expert (every chip of the
        column, the traffic of BROADCAST)"""
        m = self.mapping()
        if mode == "plain":
            return m
        assert mode in ("rc", "all"), mode
        for e in range(E_ALL):
            if mode == "all":
                m[e] = 0x5F00 | m[e]
            elif self.rep[l, e] >= 0:
                m[e] = 0x5000 | (1 << (8 + int(self.rep[l, e]) // COLS)) | m[e]
        return m

    def cmp_page(self, l, on=True):
        """u16 [384 + 32 R] choice table page of layer l for moe_compute's tilize cores (tilize_rc_choice.hpp): [0] experts
        with a copy (0 = off), [1] EPC, [2] experts per column, [3] choice rule (1: minmax_rule()), [8 + c] first expert
        of column c, [32 + e] the copy of expert e as (row of its chip << 8) | its local slot, or 0xFFFF"""
        W = E_ALL + ROWS * COLS * self.R
        assert C_HDR + E_ALL <= W, W
        t = np.full(W, 0xFFFF, dtype=np.uint16)
        t[:C_HDR] = 0
        t[1], t[2] = EPC, 48
        t[3] = 1 if minmax_rule() else 0
        t[8 : 8 + COLS] = np.arange(COLS) * 48
        n = 0
        for (l2, c, j), e in self.slot_src.items():
            if l2 == l:
                t[C_HDR + e] = ((c // COLS) << 8) | (EPC + j)
                n += 1
        t[0] = n if on else 0
        return t

    def table(self, l, col, on=True):
        """u16 [W_TAB] choice table of layer l for mesh column col (rc_choice.cpp layout); on=False: no replica entries"""
        t = np.full(W_TAB, 0xFFFF, dtype=np.uint16)
        t[0:T_LUT] = 0
        t[1] = col * 48
        es = np.arange(col * 48, col * 48 + 48)
        t[T_LUT + es] = np.arange(48)
        t[T_HOME : T_HOME + 48] = np.arange(48) // EPC
        ents = []
        if on:
            for (l2, c, j), e in sorted(self.slot_src.items(), key=lambda kv: kv[1]):
                if l2 == l and c % COLS == col:
                    ents.append((e - col * 48, c // COLS, self.gid(c, j)))
        assert T_ENT + ENT_W * len(ents) <= W_TAB
        t[0] = len(ents)
        for i, (li, rr, g) in enumerate(ents):
            t[T_REP + li] = i
            t[T_ENT + ENT_W * i : T_ENT + ENT_W * i + 4] = (li, rr, g, 0)
        return t

    def choice_ref(self, l, ids):
        """host reference of rc_choice for one column's all-gathered ids [T4, K] -> renamed ids, per mesh column"""
        out = {}
        for col in range(COLS):
            t = self.table(l, col)
            x = ids.copy()
            nr = int(t[0])
            if nr:
                cnt = np.zeros(48, np.int64)
                for e in x.reshape(-1):
                    if e < E_ALL and t[T_LUT + e] < 48:
                        cnt[t[T_LUT + e]] += 1
                u = -(-cnt // 32)
                ld = np.zeros(4, np.int64)
                for li in range(48):
                    if t[T_REP + li] == 0xFFFF:
                        ld[t[T_HOME + li]] += u[li]
                moved = set()
                for i in range(nr):
                    li, rr = int(t[T_ENT + ENT_W * i]), int(t[T_ENT + ENT_W * i + 1])
                    if u[li] == 0:
                        continue
                    h = int(t[T_HOME + li])
                    if ld[rr] < ld[h]:
                        ld[rr] += u[li]
                        moved.add(i)
                    else:
                        ld[h] += u[li]
                for idx in np.ndindex(x.shape):
                    e = int(x[idx])
                    if e < E_ALL and t[T_LUT + e] < 48:
                        ri = int(t[T_REP + t[T_LUT + e]])
                        if ri != 0xFFFF and ri in moved:
                            x[idx] = t[T_ENT + ENT_W * ri + 2]
            out[col] = x
        return out


_STATE = {"plan": None, "tab": None, "disp": {}, "cmp": {}, "on": True}


def plan():
    if _STATE["plan"] is None:
        path = os.environ.get("DSV41_MOE_RC_TABLE", "")
        assert path, "DSV41_MOE_RC needs DSV41_MOE_RC_TABLE (npz with rep_r<R> [40, 384])"
        _STATE["plan"] = Plan.load(path, rc_R())
    return _STATE["plan"]


def mesh_mapper(md):
    rows, cols = tuple(md.shape)
    return ttnn.ShardTensor2dMesh(md, dims=(0, 1), mesh_shape=(rows, cols))


def table_tensor(md, on=True):
    """the choice tables of every layer, [rows, cols, L, W_TAB] u16 (one per mesh device: its column's), DRAM"""
    p = plan()
    rows, cols = tuple(md.shape)
    host = np.zeros((rows, cols, p.L, W_TAB), dtype=np.int32)
    for c in range(cols):
        for l in range(p.L):
            host[:, c, l] = p.table(l, c, on=on).astype(np.int32)
    return torch.from_numpy(host)


def tables(md):
    """the persistent table tensor of the model (rc_choice reads page = layer)"""
    if _STATE["tab"] is None:
        _STATE["tab"] = ttnn.from_torch(
            table_tensor(md, on=True),
            device=md,
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mesh_mapper(md),
        )
    return _STATE["tab"]


def set_tables(md, on):
    """switch the replica choice on / off in place (the traces keep the table addresses): the rc_choice op's tables and
    every installed layer's tilize choice page"""
    _STATE["on"] = bool(on)
    if _STATE["tab"] is not None:
        host = ttnn.from_torch(
            table_tensor(md, on=on), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=mesh_mapper(md)
        )
        ttnn.copy_host_to_device_tensor(host, _STATE["tab"])
    for layer, t in sorted(_STATE["cmp"].items()):
        host = ttnn.from_torch(
            _cmp_host(layer, on), dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
        )
        ttnn.copy_host_to_device_tensor(host, t)


def _cmp_host(layer, on):
    """moe_compute's mapping of layer l with the tilize choice table as its last page, [32 + 1, 384 + 32 R]"""
    p = plan()
    m = torch.tensor(p.mapping(), dtype=torch.int32).unsqueeze(0).repeat(ROWS * COLS, 1)
    return torch.cat([m, torch.from_numpy(p.cmp_page(layer, on).astype(np.int32)).unsqueeze(0)], 0)


def _disp_host(md, layer, mode):
    m = torch.tensor(plan().disp_mapping(layer, mode), dtype=torch.int32).unsqueeze(0).repeat(ROWS * COLS, 1)
    return m


def set_dispatch(md, mode):
    """rewrite every installed layer's dispatch mapping in place (DSV41_MOE_RC_DISPATCH=sparse): plain (stock sparse
    dispatch, only for the choice off), rc (home + replica chips) or all (every chip of the column)"""
    for layer, t in sorted(_STATE["disp"].items()):
        host = ttnn.from_torch(
            _disp_host(md, layer, mode), dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(md)
        )
        ttnn.copy_host_to_device_tensor(host, t)


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def rc_choice(o_idx, tab, layer, npart=None):
    """rename the moved replicated experts' ids of the dispatch metadata o_idx [1, T4, K] u16 (L1, drain core) in place;
    npart (default DSV41_MOE_RC_NPART, else 2 when o_idx is one local shard): RISC-Vs that split the id rows"""
    sh = [int(v) for v in o_idx.shape]
    T4, K = sh[-2], sh[-1]
    mc = o_idx.memory_config()
    if mc.shard_spec is not None:
        core_set = mc.shard_spec.grid
    else:
        core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))])
    # the rows of the L1 shard sit at the L1-aligned page size (16 B), as moe_compute's tilize reads them
    assert mc.buffer_type == ttnn.BufferType.L1, mc
    idx_page = (K * 2 + 15) // 16 * 16
    # one shard on this core with every row: the kernel edits the rows in place, no NOC copies
    local = int(mc.shard_spec is not None and core_set.num_cores() == 1 and mc.shard_spec.shape[0] >= T4)
    if npart is None:
        npart = int(os.environ.get("DSV41_MOE_RC_NPART", "2" if local else "1"))
    assert npart in (1, 2) and (npart == 1 or local), (npart, local)
    scratch = npart * (W_TAB * 2 + 128) + (0 if local else T4 * idx_page)
    cb = ttnn.CBDescriptor(
        total_size=(scratch + 63) // 64 * 64,
        core_ranges=core_set,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint16, page_size=(scratch + 63) // 64 * 64)
        ],
    )
    configs = [ttnn.ReaderConfigDescriptor(), ttnn.WriterConfigDescriptor()]
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=f"{KDIR}/rc_choice.cpp",
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_set,
            compile_time_args=[0, T4, K, W_TAB, idx_page, local, part, npart, 0] + _acc(o_idx) + _acc(tab),
            runtime_args=ttnn.RuntimeArgs(),
            common_runtime_args=[o_idx.buffer_address(), tab.buffer_address(), int(layer)],
            config=configs[part],
        )
        for part in range(npart)
    ]
    sems = (
        [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_set, initial_value=0) for i in range(2)] if npart == 2 else []
    )
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=[cb])
    prog.custom_program_hash = (0x7C1 << 40) | (
        hash((T4, K, W_TAB, local, npart, tuple(_acc(o_idx)), tuple(_acc(tab)))) & ((1 << 40) - 1)
    )
    ttnn.generic_op([tab, o_idx], prog)
    return o_idx


def _tile_bytes(dt):
    """bytes of one 32 x 32 tile (bfp: 16-element blocks share one exponent byte)"""
    return {ttnn.bfloat4_b: 512 + 64, ttnn.bfloat8_b: 1024 + 64, ttnn.bfloat16: 2048}[dt]


def _pairs_tensor(md, pairs_of_dev):
    """u32 [rows, cols, 1, PR_WORDS]: page of device d = [NP, s0, d0, ...]"""
    rows, cols = tuple(md.shape)
    host = np.zeros((rows, cols, 1, PR_WORDS), dtype=np.int64)
    for d in range(rows * cols):
        prs = pairs_of_dev.get(d, [])
        assert 1 + 2 * len(prs) <= PR_WORDS
        host[d // cols, d % cols, 0, 0] = len(prs)
        for i, (s, t) in enumerate(prs):
            host[d // cols, d % cols, 0, 1 + 2 * i] = s
            host[d // cols, d % cols, 0, 2 + 2 * i] = t
    return ttnn.from_torch(
        torch.from_numpy(host.astype(np.int32)),
        device=md,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=mesh_mapper(md),
    )


def copy_slots(src, dst, pairs_of_dev, n_cores=8):
    """dst[:, :, d_slot] = src[:, :, s_slot] on every chip, the (s_slot, d_slot) pairs of chip d in pairs_of_dev[d]"""
    md = src.device()
    ss, ds = [int(v) for v in src.shape], [int(v) for v in dst.shape]
    assert len(ss) == 6 and ss[1] == 1 and ss[0] == ds[0] and ss[3:] == ds[3:], (ss, ds)
    O, E_SRC, E_DST = ss[0], ss[2], ds[2]
    chunk = ss[3] * ss[4] // 32 * (ss[5] // 32)
    page = _tile_bytes(src.dtype)
    piece = 32
    pr = _pairs_tensor(md, pairs_of_dev)
    pr_bytes = PR_WORDS * 4
    n_cores = min(n_cores, O)
    grid = md.compute_with_storage_grid_size()
    cores = [(i % grid.x, i // grid.x) for i in range(n_cores)]
    core_set = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x, y)) for x, y in cores])
    rt = ttnn.RuntimeArgs()
    per = (O + n_cores - 1) // n_cores
    for i, (x, y) in enumerate(cores):
        rt[x][y] = [min(O, i * per), min(O, (i + 1) * per)]
    size = pr_bytes + piece * page
    cb = ttnn.CBDescriptor(
        total_size=size,
        core_ranges=core_set,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=size)],
    )
    k = ttnn.KernelDescriptor(
        kernel_source=f"{KDIR}/rc_copy.cpp",
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_set,
        compile_time_args=[0, E_SRC, E_DST, chunk, page, piece, pr_bytes] + _acc(src) + _acc(dst) + _acc(pr),
        runtime_args=rt,
        common_runtime_args=[src.buffer_address(), dst.buffer_address(), pr.buffer_address()],
        config=ttnn.ReaderConfigDescriptor(),
    )
    prog = ttnn.ProgramDescriptor(kernels=[k], semaphores=[], cbs=[cb])
    ttnn.generic_op([src, pr, dst], prog)
    ttnn.synchronize_device(md)
    ttnn.deallocate(pr)


def _rotated(host, md, d):
    """multi-device host tensor whose device (r, c) holds the shard of device ((r + d) % rows, c)"""
    rows, cols = tuple(md.shape)
    sh = ttnn.get_device_tensors(host)
    assert len(sh) == rows * cols
    return ttnn.from_host_shards([sh[((i // cols + d) % rows) * cols + i % cols] for i in range(rows * cols)], md.shape)


def build_weights(md, layer, w12, host_file, mem12, mem12r):
    """the 12 + R slot tensor of one prepared weight (w0_w1 or w2) from its 12-slot device tensor w12 and its cache file"""
    p = plan()
    R = p.R
    rows, cols = tuple(md.shape)
    sh = [int(v) for v in w12.shape]
    dst = ttnn.allocate_tensor_on_device(ttnn.Shape(sh[:2] + [sh[2] + R] + sh[3:]), w12.dtype, w12.layout, md, mem12r)
    copy_slots(w12, dst, {d: [(s, s) for s in range(EPC)] for d in range(rows * cols)})
    by_rot = {}
    for (l, c, j), e in p.slot_src.items():
        if l != layer:
            continue
        h = seq_chip(e)
        d = ((h // cols) - (c // cols)) % rows
        by_rot.setdefault(d, {}).setdefault(c, []).append((e - (h // cols * EPC) - (h % cols) * 48, EPC + j))
    if by_rot:
        host = ttnn.load_tensor(host_file)
        for d, pairs in sorted(by_rot.items()):
            tmp = ttnn.to_device(_rotated(host, md, d), md, memory_config=mem12)
            copy_slots(tmp, dst, pairs)
            ttnn.deallocate(tmp)
        del host
    return dst


def layer_of(cache_dir):
    """model layer id from the expert cache dir name (.../layer_<id>_r40)"""
    import re

    m = re.match(r"layer_(\d+)_", os.path.basename(os.path.normpath(cache_dir)) + "_")
    return int(m.group(1)) if m else None


def install(block, cache_dir):
    """replace the 12-slot expert tensors and the mapping of a DSV41MoEBlock by the 12 + R slot ones"""
    import json

    p = plan()
    md = block.mesh_device
    es = block.decode.expert_state
    if getattr(es, "rc_layer", None) is not None:
        return
    layer = layer_of(cache_dir)
    if layer is None or layer >= p.L or (layers() is not None and layer not in layers()):
        return
    from models.demos.blackhole.deepseek_v41_flash.tt import moe_place

    assert not moe_place.cache_suffix(
        layer
    ), "DSV41_MOE_RC: replicas assume the sequential expert map (DSV41_MOE_PLACE unset)"
    tag = "bfp8" if es.tt_w0_w1.dtype == ttnn.bfloat8_b else "bfp4"
    meta = json.load(open(os.path.join(cache_dir, f"moe_meta_{tag}.json")))
    assert int(meta["E"]) == EPC and int(meta["L"]) == 1, meta
    wmc12, wmcr = (
        ttnn.experimental.get_weight_mem_configs(
            md, num_layers=1, experts_per_device=e, hidden_size=meta["K"], intermediate_size=meta["N"], has_bias=False
        )
        for e in (EPC, EPC + p.R)
    )
    w01 = build_weights(
        md, layer, es.tt_w0_w1, os.path.join(cache_dir, f"moe_w0_w1_{tag}.tensorbin"), wmc12.w0_w1, wmcr.w0_w1
    )
    w2 = build_weights(md, layer, es.tt_w2, os.path.join(cache_dir, f"moe_w2_{tag}.tensorbin"), wmc12.w2, wmcr.w2)
    ttnn.deallocate(es.tt_w0_w1)
    ttnn.deallocate(es.tt_w2)
    es.tt_w0_w1, es.tt_w2 = w01, w2
    m = torch.tensor(p.mapping(), dtype=torch.int32).unsqueeze(0).repeat(ROWS * COLS, 1)
    old = es.tt_expert_mapping
    es.tt_expert_mapping = ttnn.from_torch(
        m,
        device=md,
        dtype=old.dtype,
        layout=old.layout,
        memory_config=old.memory_config(),
        mesh_mapper=ttnn.ReplicateTensorToMesh(md),
    )
    if dispatch_mode() == "sparse":
        es.rc_disp_map = ttnn.from_torch(
            _disp_host(md, layer, "rc"),
            device=md,
            dtype=old.dtype,
            layout=old.layout,
            memory_config=old.memory_config(),
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        _STATE["disp"][int(layer)] = es.rc_disp_map
    if choice_mode() == "tilize":
        os.environ["MOE_COMPUTE_RC_CHOICE"] = "1"  # moe_compute reads the extra mapping page as the choice table
        es.rc_cmp_map = ttnn.from_torch(
            _cmp_host(layer, _STATE["on"]),
            device=md,
            dtype=old.dtype,
            layout=old.layout,
            memory_config=old.memory_config(),
            mesh_mapper=ttnn.ReplicateTensorToMesh(md),
        )
        _STATE["cmp"][int(layer)] = es.rc_cmp_map
    else:
        tables(md)
    es.rc_layer = int(layer)
