# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DRAM -> DRAM tile gather (kernels/prefill/pf_gather.cpp) between the decode weight layouts (bank-sharded Matvec /
Experts tensors) and standard interleaved TILE tensors. Tables are built on the host once per weight shape and kept
on device; a call costs one read + one write of the tiles.

  experts_to_bank(...)  standard xp_gu / xp_dn -> the decode Experts bank layout (tt/mk/experts.py, ks 2)
  matvec_to_std(...)    a decode Matvec's weight (mv.tile_src) -> standard [K, N] TILE (for the prefill matmuls)"""

from __future__ import annotations

import functools
import os

import numpy as np
import torch

import ttnn
from models.autoports.qwen_qwen4_35b_a3b.tt import pf_desc
from models.autoports.qwen_qwen4_35b_a3b.tt import prefill_gr as _gr  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import MODEL_DIR
from models.autoports.qwen_qwen4_35b_a3b.tt.mk.ksrc import inline_source as _inline_source  # noqa: E402

inline_source = functools.lru_cache(maxsize=None)(_inline_source)  # once per process (~0.1 ms per kernel per call)

KDIR = os.path.join(MODEL_DIR, "kernels", "prefill")  # sources inlined: snapshot-safe
NBANKS = 8
BATCH = 16


def word(t, i):
    return (np.int64(t) << 28) | np.asarray(i, dtype=np.int64)


def upload_table(mesh, src_words, dst_words):
    e = np.stack([np.asarray(src_words, np.int64), np.asarray(dst_words, np.int64)], 1).reshape(-1)
    e = np.concatenate([e, np.zeros((-len(e)) % 16, np.int64)])
    t = torch.from_numpy(e.astype(np.uint32).view(np.int32)).reshape(-1, 16)
    return ttnn.from_torch(t, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip


class Gather:
    def __init__(self, mesh):
        self.mesh = mesh
        g = mesh.compute_with_storage_grid_size()
        self.cores = [ttnn.CoreCoord(x, y) for y in range(int(g.y)) for x in range(int(g.x))]
        self.crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(int(g.x) - 1, int(g.y) - 1))])

    def run(self, table, n_entries, page_bytes, tensors):
        """tensors: up to 4 of (tensor, kind 0 interleaved | 1 bank-sharded, shard_pages); the last is the output"""

        def build():
            targs = []
            for t, kind, shp in tensors:
                targs += [t.buffer_address(), kind, shp]
            targs += [0, 0, 1] * (4 - len(tensors))
            nc = len(self.cores)
            rt, ca, cdefs = ttnn.RuntimeArgs(), [], []
            if _gr.CARGS:  # common args, each core computes its entry range (kernels/prefill/pf_cargs.hpp)
                ca = [table.buffer_address(), n_entries, nc, page_bytes] + targs
                cdefs = [("PF_CARGS", "1"), ("PF_GX", str(int(self.mesh.compute_with_storage_grid_size().x)))]
            else:
                for i, c in enumerate(self.cores):
                    e0, e1 = (i * n_entries // nc) // 8 * 8, (
                        (i + 1) * n_entries // nc
                    ) // 8 * 8 if i + 1 < nc else n_entries
                    rt[c.x][c.y] = [table.buffer_address(), e0, e1 - e0, page_bytes] + targs
            cbs = [ttnn.CBDescriptor(total_size=BATCH * page_bytes + 512, core_ranges=self.crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=0, data_format=ttnn.uint32, page_size=BATCH * page_bytes + 512)])]  # fmt: skip
            kd = ttnn.KernelDescriptor(
                kernel_source=inline_source(os.path.join(KDIR, "pf_gather.cpp")), source_type=ttnn.KernelDescriptor.SourceType.SOURCE_CODE,
                core_ranges=self.crs, compile_time_args=[], runtime_args=rt, common_runtime_args=ca, defines=cdefs,
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0,
                                                         noc=ttnn.NOC.RISCV_0_default))  # fmt: skip
            prog = ttnn.ProgramDescriptor(kernels=[kd], semaphores=[], cbs=cbs)
            return prog

        prog = pf_desc.get(
            (
                "gather",
                id(self),
                _gr.CARGS,
                table.buffer_address(),
                n_entries,
                page_bytes,
                tuple((t.buffer_address(), kind, shp) for t, kind, shp in tensors),
            ),
            build,
        )
        ttnn.generic_op([table] + [t for t, _, _ in tensors], prog)
        return tensors[-1][0]


def experts_bank_words(E=256, kt=64, nt_gu=8, kt_d=4, nt_d=64, slots=None):
    """(src words, dst words) for xp_gu [E, 2048, 256] (tensor 0) + xp_dn [E, 128, 2048] (tensor 1) interleaved ->
    slots 0 .. E-1 of the bank tensor (tensor 2; shard pages slots * 96, slots >= E)"""
    src, dst = [], []
    sp = (slots or E) * 96
    for b in range(NBANKS):
        j, h = b % 4, b // 4
        i = np.arange(32)
        e = np.arange(E)[:, None]
        g = word(0, e * kt * nt_gu + (32 * h + i)[None] * nt_gu + j)
        u = word(0, e * kt * nt_gu + (32 * h + i)[None] * nt_gu + 4 + j)
        ii = np.arange(32)
        nh, k, n4 = ii // 16, (ii % 16) // 4, ii % 4
        d = word(1, e * kt_d * nt_d + k[None] * nt_d + (8 * b + 4 * nh + n4)[None])
        s = np.concatenate([g, u, d], 1)  # [E, 96]
        src.append(s.reshape(-1))
        dst.append(word(2, b * sp + np.arange(E * 96)))
    return np.concatenate(src), np.concatenate(dst)


def bank_tensor_empty(mesh, E=256, dtype=ttnn.bfloat8_b):
    rows = E * 96 * 32
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NBANKS - 1, 0))]),
                          [rows, 32], ttnn.ShardOrientation.ROW_MAJOR)  # fmt: skip
    mc = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)
    return ttnn.empty([1, 1, rows, NBANKS * 32], dtype, ttnn.TILE_LAYOUT, mesh, mc)


class ExpertsToBank:
    """standard xp_gu / xp_dn (DRAM interleaved TILE) -> a new decode-layout bank tensor"""

    def __init__(self, mesh, E=256, page_bytes=1088, dtype=ttnn.bfloat8_b, shared=False):
        """shared: the bank gets slot E = the shared expert (sh_gu [2048, 256], sh_dn [128, 2048]; as the decode MoE
        stage's tensor, E + 1 = 257 slots)"""
        self.g = Gather(mesh)
        self.E, self.pb, self.dtype = E, page_bytes, dtype
        self.slots = E + (1 if shared else 0)
        s, d = experts_bank_words(E, slots=self.slots)
        self.n = len(s)
        self.table = upload_table(mesh, s, d)
        self.table_sh = None
        if shared:  # the inverse of prefill_dense.shared_expert_words (bank slot E -> sh_gu / sh_dn)
            from models.autoports.qwen_qwen4_35b_a3b.tt.prefill_dense import shared_expert_words

            a, b = shared_expert_words(E, self.slots)
            m = (np.int64(1) << 28) - 1
            self.n_sh = len(a)
            self.table_sh = upload_table(mesh, word((b >> 28) - 1, b & m), word(2, a & m))

    def __call__(self, gu, dn, sh_gu=None, sh_dn=None):
        out = bank_tensor_empty(self.g.mesh, self.slots, self.dtype)
        self.g.run(self.table, self.n, self.pb, [(gu, 0, 1), (dn, 0, 1), (out, 1, self.slots * 96)])
        if self.table_sh is not None:
            self.g.run(self.table_sh, self.n_sh, self.pb, [(sh_gu, 0, 1), (sh_dn, 0, 1), (out, 1, self.slots * 96)])
        return out

    def release(self):
        for t in (self.table, self.table_sh):
            if t is not None:
                ttnn.deallocate(t)


def matvec_words(mv):
    """(src, dst) words: decode Matvec weight (tensor 0, bank-sharded, mv.shard_tiles) -> standard [kt*32, nt*32]
    interleaved TILE (tensor 1, page k * nt + n)"""
    ts = np.asarray(mv.tile_src, dtype=np.int64)
    flat = np.nonzero(ts >= 0)[0]
    return word(0, ts[flat]), word(1, flat)


def unpermute_cols(w, inv):
    """w [1, 1, K, Np] TILE (a gathered decode weight whose columns are permuted inside tiles, e.g. GDN in_proj:
    gdn_layout.in_proj_perm) -> [1, 1, K, Np] bf16 TILE in natural column order: column j = w column inv[j]. inv: uint32
    ROW_MAJOR [1, Np] on device. Exact (bf8 -> bf16 is exact; transposes and the row gather move values)."""
    K, Np = w.shape[-2], w.shape[-1]
    w16 = ttnn.typecast(w, ttnn.bfloat16) if w.dtype != ttnn.bfloat16 else w
    wt = ttnn.transpose(w16, -2, -1)
    if w16 is not w:
        ttnn.deallocate(w16)
    rm = ttnn.to_layout(ttnn.reshape(wt, (Np, K)), ttnn.ROW_MAJOR_LAYOUT)
    ttnn.deallocate(wt)
    g = ttnn.embedding(inv, rm, layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(rm)
    out = ttnn.transpose(ttnn.reshape(g, (1, 1, Np, K)), -2, -1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ttnn.deallocate(g)
    return out


def inv_perm_table(mesh, perm, Np):
    """perm [N] (decode column i = natural column perm[i]) -> device uint32 [1, Np]: natural j <- decode column inv[j]
    (pad columns map to themselves)"""
    inv = torch.arange(Np)
    inv[perm] = torch.arange(len(perm))
    return ttnn.from_torch(inv.to(torch.int32).reshape(1, Np), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                           device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG,
                           mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))  # fmt: skip
