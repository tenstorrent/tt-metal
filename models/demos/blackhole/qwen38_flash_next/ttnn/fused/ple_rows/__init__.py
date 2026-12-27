# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``ple_rows``: the PLE injection of the MTP verify's four rows (``Qwen38TTNNPLE.inject_rows``) as ONE program.

Per token row and residual branch b, with e the row's looked-up embedding and q_b its residual:

    k_b = e W_key_b,  v = e W_value,  d_b = rms-normalized k_b . rms-normalized q_b (each with its gamma)
    c_b = sigmoid(sign(d_b) sqrt|d_b / sqrt n|),  g_b = c_b v,  h_b = g_b gamma_b / rms(g_b)
    q_b += g_b + silu(sum over four taps of h_b, h_b 3, 6 and 9 rows before)

The norms divide by scalars of a (row, branch), and rms(g_b) is c_b rms(v): the sums of k^2, q^2, k q (weighted with both
gammas) and v^2 over the 2560 columns give all of them. So two exchanges serve where the ops need four: the embedding rows,
and one statistics run per worker. Worker j (``gr_span``'s 20) owns local tile column j of every operand; the hub is
row_ccl's core with its slots and counters."""

from __future__ import annotations

import struct

import torch

import ttnn

from ...contracts import TP_SIZE
from .. import gr_span, halfprog, row_ccl, started
from .. import program as fp
from ..registry import COMPONENT, FusedKernel, enabled, register

NAME = "ple_rows"
ROWS, BRANCHES, WORKERS, TAPS, K_TILES = 4, 4, 20, 4, 80
HIDDEN, LOCAL, EPS = 2560, 640, 1e-6
BANKS, RUN = 8, 5
BLOCK = BANKS * RUN
BLOCKS, DEPTH = (BRANCHES + 1) * K_TILES // BLOCK, 3
BF16, FP32, U32 = ttnn.bfloat16, ttnn.float32, ttnn.uint32
S16, S32, T16, T32 = ROWS * 64, ROWS * 128, 2048, 4096
KERNELS = {
    name: fp.kernel_source(NAME, f"{name}.cpp")
    for name in ("worker_reader", "worker_writer", "worker_compute", "hub", "hub_compute")
}
# kernels/ple_rows.h: index -> (dtype, page bytes, pages[, tile rows]); the first two on the hub too, at one address
SHARED_CBS = {0: (BF16, S16, K_TILES, ROWS), 1: (FP32, 128, 1)}
WORKER_CBS = {
    2: (BF16, T16, DEPTH * BLOCK),
    3: (BF16, S16, BRANCHES, ROWS),
    4: (FP32, S32, BRANCHES, ROWS),
    5: (FP32, S32, BRANCHES, ROWS),
    6: (BF16, S16, TAPS * BRANCHES, ROWS),
    7: (BF16, S16, (TAPS - 1) * BRANCHES, ROWS),
    8: (BF16, T16, 1),
    9: (BF16, S16, BRANCHES, ROWS),
    10: (BF16, S16, 1, ROWS),
    11: (FP32, S32, BRANCHES, ROWS),
    12: (FP32, S32, 4 * BRANCHES, ROWS),
    13: (FP32, S32, BRANCHES, ROWS),
    14: (FP32, S32, BRANCHES, ROWS),
    15: (BF16, S16, BRANCHES, ROWS),
    16: (FP32, S32, BRANCHES, ROWS),
    17: (BF16, S16, BRANCHES, ROWS),
    18: (BF16, S16, BRANCHES, ROWS),
    19: (BF16, 9 * S16, 1),
    20: (BF16, 512, 1),
    21: (BF16, 64, 1),
    22: (BF16, 64, 1),
}
HUB_CBS = {
    2: (FP32, T32, 4 * TP_SIZE),
    3: (BF16, T16, 1),
    4: (FP32, T32, 4),
    5: (FP32, T32, 1),
    6: (FP32, T32, 2),
    7: (BF16, ROWS // 2 * LOCAL * 2, 1),
    8: (BF16, ROWS // 2 * LOCAL * 2, 1),
}


def _bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def block_weights(key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """One device's ``key`` [2560, 4 x 640] and ``value`` [2560, 640] in the workers' layout, ``[WORKERS x 400 x 32, 32]``:
    worker j's tiles are [K tile][branch] of its key columns, then [K tile] of its value column, in blocks of BLOCK; tile i
    of a block is page ``block x BLOCK + i // RUN + BANKS (i % RUN)``, so each bank holds one run of it."""

    tiles = lambda w, columns: w.reshape(K_TILES, 32, columns, WORKERS, 32).permute(3, 0, 2, 1, 4)  # noqa: E731
    own = torch.cat(
        [tiles(w, n).reshape(WORKERS, K_TILES * n, 32, 32) for w, n in ((key, BRANCHES), (value, 1))], dim=1
    )
    own = own.reshape(WORKERS * BLOCKS, BANKS, RUN, 32, 32).permute(0, 2, 1, 3, 4)  # [block][place in the run][bank]
    return own.reshape(WORKERS * BLOCKS * BLOCK * 32, 32)


def _short(rows: torch.Tensor) -> torch.Tensor:
    """``[..., 640]`` one row -> ``[WORKERS, ..., 2 x ROWS x 16]``: that row on every row of the workers' short tiles."""

    faces = rows.reshape(*rows.shape[:-1], WORKERS, 2, 1, 16)
    faces = faces.expand(*rows.shape[:-1], WORKERS, 2, ROWS, 16)
    return faces.flatten(-3).movedim(-2, 0)


def constant_pages(gamma: torch.Tensor, gamma_conv: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """One device's page per worker as uint32 words: the products of the key's and the query's gammas [4, 640] and the
    convolution norm's (fp32), then the taps [4 taps, 4, 640] (bf16), as short tiles [branch] and [tap][branch]."""

    wide = [_short(g.float()).reshape(WORKERS, -1).contiguous().view(torch.int32) for g in (gamma, gamma_conv)]
    narrow = _short(taps.to(torch.bfloat16)).reshape(WORKERS, -1).contiguous().view(torch.int32)
    return torch.cat([*wide, narrow], dim=1)


class Program:
    """The program's tensors and placement for one PLE module (made before any trace capture)."""

    def __init__(self, module) -> None:
        mesh, w = module.mesh_device, module.weights
        span = gr_span.resources(mesh)
        self.mesh, self.line, self.hub, self.workers = mesh, span.line, span.hub, span.workers
        self.ones = span.constants  # its page 0 is a row of ones, page 2 a row of WORKERS ones
        host = lambda tensor: [ttnn.to_torch(t)[0, 0] for t in ttnn.get_device_tensors(tensor)]  # noqa: E731
        up = lambda values, dtype, layout: ttnn.from_torch(  # noqa: E731
            torch.stack(values)[:, None],
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        weights = [block_weights(k, v) for k, v in zip(host(w.key), host(w.value))]
        self.weights = up(weights, BF16, ttnn.TILE_LAYOUT)
        gammas = zip(host(w.norm_key), host(w.norm_query), host(w.norm_conv), zip(*map(host, w.conv_taps)))
        pages = [constant_pages(k * q, c, torch.stack(taps)) for k, q, c, taps in gammas]
        self.constants = up(pages, U32, ttnn.ROW_MAJOR_LAYOUT)
        self.started = started.started_globals(mesh, (NAME, WORKERS), halfprog.core_set([self.hub]))

    def deallocate(self) -> None:
        for tensor in (self.weights, self.constants):
            ttnn.deallocate(tensor)

    def __call__(self, residual, embedding_rows, history, normalized) -> None:
        """``residual`` [1, 4, 32, 640] bf16 tiles, its first ROWS rows updated in place; ``embedding_rows`` this device's columns
        [1, 1, ROWS, 640] bf16 ROW_MAJOR; ``history`` [1, 9, 4, 640] the normalized rows before, ``normalized`` [1, ROWS, 4,
        640] takes this pass's (the caller's commit moves them on)."""

        for name, tensor, shape in (
            ("residual", residual, (1, BRANCHES, fp.TILE, LOCAL)),
            ("embedding rows", embedding_rows, (1, 1, ROWS, LOCAL)),
            ("history", history, (1, 9, BRANCHES, LOCAL)),
            ("normalized rows", normalized, (1, ROWS, BRANCHES, LOCAL)),
        ):
            if tuple(int(v) for v in tensor.shape) != shape or tensor.dtype != BF16:
                raise ValueError(f"{NAME}: {name} must be bf16 {shape}, got {tensor.dtype} {tensor.shape}")
        mesh = self.mesh
        noc = lambda c: mesh.worker_core_from_logical_core(ttnn.CoreCoord(*c))  # noqa: E731
        workers, hub = halfprog.core_set(self.workers), halfprog.core_set([self.hub])
        both = halfprog.core_set([*self.workers, self.hub])
        state = row_ccl._family(mesh, NAME, ROWS)
        stride = row_ccl.slot_stride(state.rows_max)
        hub_noc, hub_core = noc(self.hub), ttnn.CoreCoord(*self.hub)
        cbs = [
            fp.cb_descriptor(i, *spec[:3], cores, *spec[3:])
            for cores, table in ((both, SHARED_CBS), (workers, WORKER_CBS), (hub, HUB_CBS))
            for i, spec in table.items()
        ]
        semaphores = [fp.semaphore_descriptor(i, both) for i in range(4)]
        acc = lambda *tensors: [a for t in tensors for a in fp.accessor_args(t)]  # noqa: E731
        at = lambda *tensors: [t.buffer_address() for t in tensors]  # noqa: E731
        read = residual, self.constants, history, self.weights, self.ones
        reader_rt = [
            (ttnn.CoreCoord(*c), [j, *at(*read), hub_noc.x, hub_noc.y, self.started[0]])
            for j, c in enumerate(self.workers)
        ]
        shared = [
            fp.reader_kernel(KERNELS["worker_reader"], workers, acc(*read), reader_rt),
            fp.compute_kernel(KERNELS["worker_compute"], workers, [], fp32_dest=True),
            fp.compute_kernel(
                KERNELS["hub_compute"], hub, [_bits(1.0 / HIDDEN), _bits(EPS), _bits(HIDDEN**-0.5)], fp32_dest=True,
                unpack_to_dest_fp32=(4, 5),
            ),
        ]  # fmt: skip
        first, last = noc(self.workers[0]), noc(self.workers[-1])

        def kernels(rank, backward, forward):
            slot, half = state.slots_addr + rank * stride, TP_SIZE * stride
            writer_rt = [
                (
                    ttnn.CoreCoord(*c),
                    [j, *at(residual, normalized), hub_noc.x, hub_noc.y, slot, half, state.seq_addr],
                )
                for j, c in enumerate(self.workers)
            ]
            hub_rt = [rank, *at(embedding_rows, self.ones), state.slots_addr, stride, *state.data_addr, state.seq_addr]
            hub_rt += [*self.started, first.x, first.y, last.x, last.y]
            hub_ct = acc(embedding_rows, self.ones)
            return shared + [
                fp.writer_kernel(KERNELS["worker_writer"], workers, acc(residual, normalized), writer_rt),
                fp.reader_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + backward)]),
                fp.writer_kernel(KERNELS["hub"], hub, hub_ct, [(hub_core, hub_rt + forward)]),
            ]

        program = row_ccl.line_program(mesh, self.line, kernels, cbs, semaphores, hub_core)
        fp.run_program([embedding_rows, *read, normalized], program)


def serves(mesh, rows: int) -> bool:
    return enabled(NAME) and rows == ROWS and gr_span.serves(mesh, rows)


def composed(module, residual_rows, prepared, rows_state):
    return module.inject_rows(residual_rows, prepared, rows_state)


register(
    FusedKernel(
        name=NAME,
        replaces="the PLE injection of the verify's four rows: its projections, norms, gate and convolution with their "
        "four gathers",
        tolerance=COMPONENT,
        fused=Program.__call__,
        composed=composed,
        component_proof="tests/test_ple_rows_program_device.py: the residual and the normalized rows against the float "
        "formula, beside the op chain's error",
    )
)
