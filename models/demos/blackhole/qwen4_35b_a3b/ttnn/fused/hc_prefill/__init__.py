# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``hc_prefill``: the Qwen4 hyper-connection read / write for M tokens (K1-HC), fused prefill form.

Row-independent, one chip, any M multiple of 32 (``R [1, 4, M, 2048]`` bf16 TILE).  The stock chain (``prefill.hc.HCPrefill``,
13 + 3 programs, ~2.15 ms per sub-block at M = 2048) becomes three custom programs and the stock down matmul, all launched
from Python (generic_op, no C++ build); NO cross-core synchronisation: every core reads DRAM, computes and writes DRAM.

read:   ``norm``  -> nws ``[1, 1, M, 8192]`` (flat k = branch * 2048 + hidden): per (branch, row tile) core unit, rms norm,
                     unit = bf16(x * r), nws = bf16(unit * gamma)  (gamma = bf16 row tiles built in L1 once per core)
        down    -> ``ttnn.matmul`` on the flat shapes, an explicit 1D program config (the 4-branch sum is the K accumulation
                     in the fp32 dest; the stock chain's ``fast_reduce_nc`` and typecast disappear); bf16 ``[1, 1, M, 288]``
        small   -> injection = 2 * sigmoid(p[:, 256:260]) and lr = silu(p) (stock ops)
        ``gate`` -> block ``[1, 1, M, 2048]``: per core a run of hidden tiles x a run of row tiles, the up product (K = 8 rank
                     tiles, weights resident in L1), sigmoid, x nws, the sum over the 4 branches, all in one dest section
write:  ``wr``    -> ``R'[b] = R[b] + bf16(block * inj[b])``: per core units (row tile, chunk of hidden tiles) x 4 branches,
                     coefficient tiles built from the injection tile.

Same numerics as the stock chain: r and the stats in fp32, unit / nws rounded to bf16, gate sigmoid exact at bf16 precision,
product and branch sum in fp32 dest, one bf16 pack; weights are the stock tensors (no gamma folding into the bf8 weights).
"""

from __future__ import annotations

import struct

import ttnn

from .. import hc_program as fp

NAME = "hc_prefill"
BRANCHES = 4
HIDDEN = 2048
HIDDEN_TILES = HIDDEN // fp.TILE  # 64
FLAT = BRANCHES * HIDDEN  # 8192
FLAT_TILES = FLAT // fp.TILE  # 256
RANK_TILES = 8
BF16, FP32 = ttnn.bfloat16, ttnn.float32
TILE_BF16, TILE_FP32 = fp.TILE_BYTES[BF16], fp.TILE_BYTES[FP32]
KERNELS = {
    group: {role: fp.kernel_source(NAME, f"{group}_{role}.cpp") for role in ("reader", "compute", "writer")}
    for group in ("norm", "gate", "write")
}


def _eps_bits(eps: float) -> int:
    return struct.unpack("<I", struct.pack("<f", eps))[0]


def _split(count: int, parts: int) -> list[tuple[int, int]]:
    """``count`` items over ``parts`` runs as evenly as possible: [(first, n)]."""

    base, extra = divmod(count, parts)
    return [(i * base + min(i, extra), base + (1 if i < extra else 0)) for i in range(parts)]


def down_program_config(mt: int, n_tiles: int = 9, in0_block_w: int = 8):
    """1D multicast (in1 broadcast) config of ``[M, 8192] x [8192, 288]``: the row tiles over up to 64 cores, 1 x 3 subblocks."""

    cores = max(c for c in (64, 32, 16, 8, 4, 2, 1) if mt % c == 0)
    gx = min(cores, 8)
    return ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, cores // gx),
        in0_block_w=in0_block_w,
        out_subblock_h=1,
        out_subblock_w=3,
        per_core_M=mt // cores,
        per_core_N=n_tiles,
        fuse_batch=True,
        fused_activation=None,
        mcast_in0=False,
    )


class HCPrefillFused:
    """Fused read / write for one HC instance; ``stock`` is the ``HCPrefill`` holding the (shared) resident weights.

    ``cols_gate`` / ``cols_write``: hidden tiles per core run of the gate / write programs (divisors of 64);
    ``norm_cores``: cores per branch of the norm program (<= 27 on the 11 x 10 grid)."""

    def __init__(
        self, stock, host_w, *, cols_gate: int = 2, cols_write: int = 8, norm_cores: int = 27, sigmoid_mode: int = 2
    ):
        if not stock.inject or stock.n != 288:
            raise ValueError("HCPrefillFused takes the injecting HC form (n = 288)")
        self.stock, self.mesh = stock, stock.mesh
        self.cols_gate, self.cols_write, self.norm_cores, self.sigmoid_mode = (
            cols_gate,
            cols_write,
            norm_cores,
            sigmoid_mode,
        )
        rep = dict(device=stock.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        wdt = stock.down.dtype
        self.wdtype = wdt
        self.gamma = ttnn.from_torch(  # 256 pages of 32 values ((1 + w) / 4, flat k = branch * 64 + tile)
            host_w["norm_scale"].reshape(1, 1, BRANCHES * HIDDEN_TILES, fp.TILE).contiguous(),
            dtype=BF16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            **rep,
        )
        self.up_flat = ttnn.from_torch(  # [288, 8192]: tile (kt, branch * 64 + ht); flat n = branch * 2048 + hidden
            host_w["up"].reshape(1, 1, stock.n, FLAT).contiguous(), dtype=wdt, layout=ttnn.TILE_LAYOUT, **rep
        )
        self.down_flat = ttnn.reshape(stock.down, (1, 1, FLAT, stock.n))  # same tile pages as [1, 4, 2048, n]
        self.fidelity = ttnn.MathFidelity.HiFi4 if wdt == BF16 else ttnn.MathFidelity.HiFi2
        self.eps = _eps_bits(_eps())

    # ------------------------------------------------------------------ programs

    def _norm(self, R, nws, mt: int):
        mesh = self.mesh
        per_branch = min(mt, self.norm_cores)
        work = fp.split_work(BRANCHES * per_branch, mesh, cores=BRANCHES * per_branch)
        grid = fp.core_rectangle(work, mesh)
        runs = _split(mt, per_branch)
        item = [
            (w.core, i // per_branch, *runs[i % per_branch]) for i, w in enumerate(work)
        ]  # core, branch, rt0, count
        chunk = 16
        named = dict(
            cb_x=0, cb_gs=1, cb_g=2, cb_scaler=3, cb_eps=4, cb_x2=5, cb_var=6, cb_r=7, cb_u=8, cb_out=16,
            hidden_tiles=HIDDEN_TILES, chunk=chunk, branches=BRANCHES, eps_bits=self.eps,
        )  # fmt: skip
        cb = lambda i, dt, page, pages: fp.cb_descriptor(i, dt, page, pages, grid)  # noqa: E731
        cbs = [
            cb(0, BF16, TILE_BF16, 2 * HIDDEN_TILES),
            cb(1, BF16, 64, HIDDEN_TILES),
            cb(2, BF16, TILE_BF16, HIDDEN_TILES),
            cb(3, FP32, TILE_FP32, 1),
            cb(4, BF16, TILE_BF16, 1),
            cb(5, FP32, TILE_FP32, HIDDEN_TILES),
            cb(6, FP32, TILE_FP32, 1),
            cb(7, FP32, TILE_FP32, 1),
            cb(8, BF16, TILE_BF16, chunk),
            cb(16, BF16, TILE_BF16, 2 * chunk),
        ]
        k = KERNELS["norm"]
        reader = fp.reader_kernel(
            k["reader"],
            grid,
            fp.accessor_args(R) + fp.accessor_args(self.gamma),
            [(c, [R.buffer_address(), self.gamma.buffer_address(), b, rt0, n, mt]) for c, b, rt0, n in item],
            named=named,
        )
        writer = fp.writer_kernel(
            k["writer"],
            grid,
            fp.accessor_args(nws),
            [(c, [nws.buffer_address(), b, rt0, n]) for c, b, rt0, n in item],
            named=named,
        )
        compute = fp.compute_kernel(
            k["compute"], grid, [], [(c, [n]) for c, _b, _rt0, n in item], named=named, fp32_dest=True
        )
        fp.run_program([R, self.gamma, nws], fp.program_descriptor([reader, writer, compute], cbs=cbs))

    def _gate(self, lr, nws, block, mt: int):
        mesh = self.mesh
        cols = self.cols_gate
        groups = HIDDEN_TILES // cols
        grid_cores = mesh.compute_with_storage_grid_size()
        row_groups = max(1, min(mt, grid_cores.x * grid_cores.y // groups))
        work = fp.split_work(groups * row_groups, mesh, cores=groups * row_groups)
        grid = fp.core_rectangle(work, mesh)
        runs = _split(mt, row_groups)
        item = [(w.core, (i % groups) * cols, *runs[i // groups]) for i, w in enumerate(work)]  # core, ht0, rt0, count
        wtile = fp.TILE_BYTES[self.wdtype]
        named = dict(cb_lr=0, cb_nws=1, cb_wu=2, cb_out=16, cols=cols, sigmoid_mode=self.sigmoid_mode)
        cbs = [
            fp.cb_descriptor(0, BF16, TILE_BF16, 2 * RANK_TILES, grid),
            fp.cb_descriptor(1, BF16, TILE_BF16, 2 * cols * BRANCHES, grid),
            fp.cb_descriptor(2, self.wdtype, wtile, cols * BRANCHES * RANK_TILES, grid),
            fp.cb_descriptor(16, BF16, TILE_BF16, 2 * cols, grid),
        ]
        k = KERNELS["gate"]
        reader = fp.reader_kernel(
            k["reader"],
            grid,
            fp.accessor_args(lr) + fp.accessor_args(nws) + fp.accessor_args(self.up_flat),
            [
                (c, [lr.buffer_address(), nws.buffer_address(), self.up_flat.buffer_address(), ht0, rt0, n])
                for c, ht0, rt0, n in item
            ],
            named=named,
        )
        writer = fp.writer_kernel(
            k["writer"],
            grid,
            fp.accessor_args(block),
            [(c, [block.buffer_address(), ht0, rt0, n]) for c, ht0, rt0, n in item],
            named=named,
        )
        compute = fp.compute_kernel(
            k["compute"],
            grid,
            [],
            [(c, [n]) for c, _ht0, _rt0, n in item],
            named=named,
            fp32_dest=True,
            dst_full_sync=True,
            fidelity=self.fidelity,
        )
        fp.run_program([lr, nws, self.up_flat, block], fp.program_descriptor([reader, writer, compute], cbs=cbs))

    def _write(self, block, injection, R, out, mt: int):
        mesh = self.mesh
        cols = self.cols_write
        chunks = HIDDEN_TILES // cols
        units = mt * chunks
        grid_cores = mesh.compute_with_storage_grid_size()
        work = fp.split_work(units, mesh, cores=min(units, grid_cores.x * grid_cores.y))
        grid = fp.core_rectangle(work, mesh)
        named = dict(cb_block=0, cb_res=1, cb_coef=2, cb_upd=3, cb_inj=4, cb_out=16, cols=cols, chunks=chunks)
        cbs = [
            fp.cb_descriptor(0, BF16, TILE_BF16, 2 * cols, grid),
            fp.cb_descriptor(1, BF16, TILE_BF16, 2 * BRANCHES * cols, grid),
            fp.cb_descriptor(2, BF16, TILE_BF16, 2 * BRANCHES, grid),
            fp.cb_descriptor(3, BF16, TILE_BF16, BRANCHES * cols, grid),
            fp.cb_descriptor(4, BF16, TILE_BF16, 1, grid),
            fp.cb_descriptor(16, BF16, TILE_BF16, 2 * BRANCHES * cols, grid),
        ]
        k = KERNELS["write"]
        reader = fp.reader_kernel(
            k["reader"],
            grid,
            fp.accessor_args(block) + fp.accessor_args(R) + fp.accessor_args(injection),
            [
                (w.core, [block.buffer_address(), R.buffer_address(), injection.buffer_address(), w.start, w.count, mt])
                for w in work
            ],
            named=named,
        )
        writer = fp.writer_kernel(
            k["writer"],
            grid,
            fp.accessor_args(out),
            [(w.core, [out.buffer_address(), w.start, w.count, mt]) for w in work],
            named=named,
        )
        compute = fp.compute_kernel(
            k["compute"], grid, [], [(w.core, [w.count]) for w in work], named=named, fp32_dest=True
        )
        fp.run_program([block, R, injection, out], fp.program_descriptor([reader, writer, compute], cbs=cbs))

    # ------------------------------------------------------------------ chain

    def _alloc(self, shape, like):
        t = fp.allocate(shape, BF16, ttnn.TILE_LAYOUT, self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        t.update_tensor_topology(like.tensor_topology())  # generic_op leaves the allocation's default placement
        return t

    def read(self, R):
        """R [1,4,M,2048] bf16 TILE -> (block [1,1,M,2048], injection [1,1,M,4]), the contract of ``HCPrefill.read``."""
        from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import INJECT_COLS, RANK

        s = self.stock
        m = int(R.shape[2])
        mt = m // fp.TILE
        nws = self._alloc((1, 1, m, FLAT), R)
        self._norm(R, nws, mt)
        p = ttnn.matmul(
            nws,
            self.down_flat,
            dtype=BF16,
            memory_config=s.dram,
            compute_kernel_config=s.ckc_w,
            program_config=down_program_config(mt),
        )  # [1,1,M,288]
        inj_rows = ttnn.slice(p, (0, 0, 0, RANK), (1, 1, m, RANK + INJECT_COLS), memory_config=s.dram)
        injection = ttnn.multiply(  # 2*sigmoid (SIGMOID param 4.0 = vector mode RC, as HCStock)
            inj_rows,
            2.0,
            input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID, 4.0, 0.0)],
            memory_config=s.dram,
        )
        ttnn.deallocate(inj_rows)
        lr = ttnn.silu(
            p, memory_config=s.dram
        )  # cols >= 256 hit zero rows of `up`: inert (and unread by the gate: K = 8 tiles)
        ttnn.deallocate(p)
        block = self._alloc((1, 1, m, HIDDEN), R)
        self._gate(lr, nws, block, mt)
        ttnn.deallocate(lr)
        ttnn.deallocate(nws)
        return block, injection

    def write(self, block, injection, R):
        """R'[b] = R[b] + injection[b] * block, the contract of ``HCPrefill.write``."""
        m = int(R.shape[2])
        out = self._alloc((1, BRANCHES, m, HIDDEN), R)
        self._write(block, injection, R, out, m // fp.TILE)
        return out

    def deallocate(self):
        for t in (self.gamma, self.up_flat):
            ttnn.deallocate(t)


def _eps() -> float:
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.hcdense_consts import EPS

    return float(EPS)
