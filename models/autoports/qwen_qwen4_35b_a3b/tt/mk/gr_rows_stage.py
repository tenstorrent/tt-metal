# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4c: the GR stream r <-> [B, 8192] fp32 DRAM rows as one MK program (kernels/stages/gr_rows.hpp), replacing the
~7 ttnn ops of each MtpFuseDev.rows / .write (the chained step runs 4 gathers and 2-3 scatters: ~45 of its ~100
fusion ops, ~0.8 ms of 13.3 at U=1).

install(F, ds) (QWEN4_FUSE_MK=1) swaps an MtpFuseDev's rows / write for these programs. The programs bake their
tensors' addresses, so every gather writes a persistent rows buffer and every scatter reads one (the fused rows are
copied into it first: one ttnn.copy)."""

from __future__ import annotations

import ttnn

from .builder import Call, MkBuilder, Stage
from .gr_stage import _mat_to_stream as _m2s
from .layer import LayerHandle, dense_marks, use_l1_pool


class GrRows(Stage):
    """BRISC on every stream core; mode 0 gather (r -> rows), 1 scatter (rows -> r)"""

    headers = ("stages/gr_rows.hpp",)

    def __init__(self, stream, rows, idx, nsc: int, mode: int):
        self.name, self.mode = f"gr_rows{mode}", int(mode)
        self.stream, self.rows, self.idx, self.nsc = stream, rows, idx, int(nsc)
        self.cores = list(stream.cores)
        R = int(stream.r.padded_shape[-2])
        assert R % len(self.cores) == 0
        self.rpc = R // len(self.cores)
        assert self.rpc % 32 == 0 and 2 * self.rpc * len(self.cores) == self.nsc, (self.rpc, self.nsc)

    def setup(self, b):
        b.role("grrows", self.cores)
        self.scr = b.cb("grrows_scr", self.cores, "u32", 1, page_bytes=8 * self.rpc + 64)

    def tensors(self):
        return [self.stream.r, self.rows, self.idx]

    def calls(self, b):
        ra, wa, ia = self.stream.r.buffer_address(), self.rows.buffer_address(), self.idx.buffer_address()
        sidx = {tuple(c): i for i, c in enumerate(self.cores)}
        ct = list(ttnn.TensorAccessorArgs(self.rows).get_compile_time_args())
        ct += list(ttnn.TensorAccessorArgs(self.idx).get_compile_time_args())
        c = dict(RPC=self.rpc, NSC=self.nsc, PAD=self.stream.B * 512, MODE=self.mode, SCR=self.scr)
        return [Call("grrows", "br", "gr_rows", c, rt=lambda chip, core: [sidx[tuple(core)], ra, wa, ia], ct=ct)]


def build_gr_rows(mesh, stream, rows, idx, nsc: int, mode: int, *, l1_extra=None):
    h = LayerHandle()
    b = MkBuilder(mesh, batch=stream.B, probe=False, tiny=True)
    use_l1_pool(b, None, l1_extra)
    b.add(GrRows(stream, rows, idx, nsc, mode))
    h.b = b
    h.mark_slot = dense_marks(b)
    h.prog = b.build()
    # as ChainDev: the stack's L1 tensors (r among them) only place the CB region; a park / restore_l1 replaces those
    # tensor objects at the same addresses (the stale r: "Input Tensor is not allocated" at capture, 03:07Z)
    keep = {id(t) for t in (rows, idx)}
    h.prog.io = [t for t in h.prog.io if id(t) in keep]
    return h


class GrRowsDev:
    """per MtpFuseDev F (one chain stack ds): persistent rows buffers and the gather / scatter programs over them"""

    def __init__(self, F, ds):
        self.F, self.mesh = F, F.mesh
        self.ex = lambda: ds.l1_tensors() + ds._pool_tensors()
        self.nsc = int(F.sc_host.numel())
        self.g, self.bufs, self.sc = {}, {}, {}

    def buf(self, name):
        t = self.bufs.get(name)
        if t is None:
            import torch

            t = ttnn.from_torch(torch.zeros(1, 1, self.F.B, 4 * 2048), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                device=self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                                mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))  # fmt: skip
            self.bufs[name] = t
        return t

    def gather(self, name):
        """r -> buf(name) (the identity index F.isc); returns the buffer (persistent: never freed by the caller)"""
        h = self.g.get(name)
        if h is None:
            h = self.g[name] = build_gr_rows(self.mesh, self.F.stream, self.buf(name), self.F.isc, self.nsc, 0,
                                             l1_extra=self.ex)  # fmt: skip
        h.prog.run()
        return self.bufs[name]

    def scatter(self, rows, chain=False):
        """r <- rows (copied into the scatter buffer first), index F.isc_chain if chain else F.isc"""
        key = "chain" if chain else "id"
        src = self.buf("sc")
        if rows is not src:
            ttnn.copy(rows, src)
        h = self.sc.get(key)
        if h is None:
            idx = self.F.isc_chain if chain else self.F.isc
            h = self.sc[key] = build_gr_rows(self.mesh, self.F.stream, src, idx, self.nsc, 1, l1_extra=self.ex)
        h.prog.run()


def install(F, ds):
    """F.rows / F.write / F.save / F.fuse through GrRowsDev (same math; the rows buffers are persistent, so the fusion's
    temporaries list must not free them)"""
    import os

    G = GrRowsDev(F, ds)
    F.grrows = G
    persist = set()
    rows0, write0 = F.rows, F.write
    nchk = [int(os.environ.get("QWEN4_FUSE_MK_CHECK", "0"))]  # eager calls compared with the ttnn path (not in traces)

    def check(tag, a, b):
        x = ttnn.to_torch(ttnn.get_device_tensors(a)[0]).float()
        y = ttnn.to_torch(ttnn.get_device_tensors(b)[0]).float()
        n = F.B
        if a is F.stream.r:  # r images: compare as the rows they hold
            x, y = F.stream.lay.from_flat(_m2s(x), n), F.stream.lay.from_flat(_m2s(y), n)
        else:
            x, y = x.reshape(-1, 8192)[:n], y.reshape(-1, 8192)[:n]
        d = (x - y).abs().max().item()
        tol = 2**-7 * max(1.0, x.abs().max().item())  # the ttnn path rounds through bf16
        print(f"[fuse_mk check] {tag} B={n} max|d|={d:.3g} {'OK' if d <= tol else 'MISMATCH'}", flush=True)
        assert d <= tol, tag

    def rows(name="e"):
        t = G.gather(name)
        persist.add(id(t))
        if nchk[0] > 0 and not F.capturing:
            nchk[0] -= 1
            ref = rows0()
            check(f"gather {name}", t, ref)
            ttnn.deallocate(ref)
        return t

    def write(r, idx=None):
        chain = idx is F.isc_chain
        if nchk[0] > 0 and not F.capturing:
            nchk[0] -= 1
            keep = ttnn.to_memory_config(F.stream.r, ttnn.DRAM_MEMORY_CONFIG)
            write0(r, idx)
            ref = ttnn.to_memory_config(F.stream.r, ttnn.DRAM_MEMORY_CONFIG)
            ttnn.copy(keep, F.stream.r)
            G.scatter(r, chain=chain)
            check(f"scatter chain={chain}", F.stream.r, ref)
            for t in (keep, ref):
                ttnn.deallocate(t)
            return
        G.scatter(r, chain=chain)

    free0 = F._free

    def _free(t):
        if id(t) in persist:
            return
        free0(t)

    def save(name):
        F.buf[name] = rows(name)

    F.rows, F.write, F._free, F.save = rows, write, _free, save
    return G
